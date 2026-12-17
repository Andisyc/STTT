"""Select identification-only Planner perturbations using recorded decision inputs."""
from __future__ import annotations

import copy
import math

import torch

from .command_evaluation_probe import _same_rng
from .planner_lora import adapter_parameters
from .planner_samples import window_samples


@torch.no_grad()
def select_b_probe(rollout, layout, window, base, reference_step, *, seed, draws=6):
    """Match ENV action RMS, then minimize absolute cosine against a real update.

    Replay the same recorded histories and common policy randomness for all candidates.
    Never score candidates using the WM or displacement labels.
    """
    sample = window_samples(window)
    params = adapter_parameters(rollout.policy)
    previous = layout.flatten(params)
    generator = torch.Generator(device=base.device).manual_seed(seed)
    rng = {'cpu': torch.Generator().manual_seed(seed).get_state()}
    # This diagnostic replays the CPU calibration policy.
    if base.device.type != 'cpu':
        raise ValueError('action-probe replay requires the CPU diagnostic policy')

    def actions(theta):
        layout.copy_to_(params, theta)
        with _same_rng(rollout.policy, rng, None):
            return rollout.policy_step(*sample[:4])[1].flatten()

    try:
        baseline = actions(base)
        ref = actions(base + reference_step) - baseline
        target = ref.norm().item()
        if target == 0:
            raise ValueError('reference update has zero action contrast')
        best = None
        for _ in range(draws):
            noise = layout.flatten({name: torch.randn(p.shape, generator=generator, device=p.device, dtype=p.dtype)
                                    if name.endswith(('lora_q_B.weight', 'lora_v_B.weight')) else torch.zeros_like(p)
                                    for name, p in params.items()})
            step = noise * (reference_step.norm() / noise.norm())
            for attempt in range(5):
                diff = actions(base + step) - baseline
                ratio = diff.norm().item() / target
                if not math.isfinite(ratio) or ratio <= 0:
                    break
                if abs(ratio - 1) <= .1:
                    cosine = torch.nn.functional.cosine_similarity(diff, ref, dim=0).abs().item()
                    if best is None or cosine < best[0]:
                        best = (cosine, step, ratio)
                    break
                step = step / ratio
        if best is None:
            raise RuntimeError('no B-only candidate matched the reference action RMS within 10%')
        return best[1], {'replay_abs_cos': best[0], 'replay_rms_ratio': best[2],
                         'reference_action_rms': target / math.sqrt(ref.numel())}
    finally:
        layout.copy_to_(params, previous)


def fit_speed_probe(rollout, layout, samples, base, vx_offset, *, seed, steps=48):
    """Distil a changed forward command into temporary Q/V LoRA at unchanged commands."""
    fit = copy.copy(rollout)
    fit.policy = copy.deepcopy(rollout.policy).eval().requires_grad_(False)
    params = adapter_parameters(fit.policy)
    layout.copy_to_(params, base)
    for p in params.values():
        p.requires_grad_(True)
    old_cmd = samples.command
    new_cmd = old_cmd.clone()
    new_cmd[:, 0] += vx_offset
    rng = {'cpu': torch.Generator().manual_seed(seed).get_state()}

    def reference(cmd):
        with _same_rng(fit.policy, rng, None):
            return fit.planner_references(*samples[:3], cmd)

    with torch.no_grad():
        target = reference(new_cmd)
        initial = (reference(old_cmd) - target).square().mean().item()
    if not initial > 0:
        raise ValueError('speed command did not change the teacher reference')
    opt = torch.optim.Adam(params.values(), lr=0.001)
    best, best_ratio = base.clone(), 1.
    for step in range(steps + 1):
        ratio = (reference(old_cmd) - target).square().mean() / initial
        value = ratio.detach().item()
        if not math.isfinite(value):
            raise ValueError('nonfinite speed-reference fit')
        if value < best_ratio:
            best, best_ratio = layout.flatten(params), value
        if step < steps:
            opt.zero_grad(set_to_none=True)
            ratio.backward()
            opt.step()
    return best, best_ratio
