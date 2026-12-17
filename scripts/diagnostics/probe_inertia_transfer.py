"""Local inertial transfer on physical G1 forks; no WM prediction or learning."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.algos.torch.sttt.path_following import command_evaluation as ev
from unilab.algos.torch.sttt.path_following import command_evaluation_probe as branches
from unilab.algos.torch.sttt.path_following.collection import integrate_command_window
from unilab.algos.torch.sttt.path_following.inertia_basis import InertiaBasis, inertia_vector
from unilab.algos.torch.sttt.path_following.transfer_scoring import predict, score
from unilab.training import ensure_registries

ROOT = Path.cwd()
OUT = ROOT / 'outputs/gerono/inertia_transfer_20261216'
TOL = np.array([.01, .01, .02])
EPS = .02 * np.array([1, .2, .2, .2, .05, .05, .05, .02, .02, .02])
BOX = [.08, .06, .12]
COMMANDS = np.array([[.3, 0., w] for w in (0., .4, -.4)], dtype=np.float32)


class BodyTrace:
    def __init__(self, playback):
        self.playback = playback
        self.rows = []

    def act(self, observation, command):
        x = self.playback.project_observation(observation)
        self.rows.append(x[0].clone())
        return self.playback.act_projected(x, command)

    def on_env_step(self, **kwargs):
        return self.playback.on_env_step(**kwargs)


def fork(s, origin, playback, basis, change, command, ticks):
    branches._restore(s, origin)
    if isinstance(change, tuple):
        basis.set_box(*change, BOX)
    else:
        basis.set_inertia(change)
    controller = BodyTrace(branches._playback_copy(playback))
    s.bind_controller(controller)
    start = ev._truth(s.env)
    torch.default_generator.manual_seed(773)
    for _ in range(ticks):
        s.set_external_command(command[None])
        s.step_once()
        if s.env.state.terminated.any() or s.env.state.truncated.any():
            raise RuntimeError('physical branch terminated')
    return torch.stack(controller.rows).numpy().astype(float), ev._path_delta(start, ev._truth(s.env))


def capture(s, origin, playback, u, policies, basis, change):
    body, motion = [], []
    for j, cmd in enumerate(COMMANDS):
        ys = []
        for i, theta in enumerate(policies if j else policies[:1]):
            u.layout.copy_to_(u._live_actor, theta)
            obs, y = fork(s, origin, playback, basis, change, cmd, 40 if j else 10)
            if not i:
                body.append(obs[1:10])
            ys.append(y)
        if j:
            motion.append(ys)
    return np.stack(body), np.array(motion)


def responses(y):
    return (y[:, 1:] - y[:, :1]) / TOL


def sensitivities(plus, minus):
    H = np.stack([a[0] - b[0] for a, b in zip(plus, minus, strict=True)], axis=-1) / (2 * EPS)
    Q = np.stack([responses(a[1]) - responses(b[1]) for a, b in zip(plus, minus, strict=True)], axis=-1) / (2 * EPS)
    return H, Q


def evaluate(nominal, H, Q, cases):
    b0, y0 = nominal
    # Channel scales from nominal movement alone, fixed before interpreting loads.
    scale = np.maximum(b0.std(axis=(0, 1)) * .05, .002)
    result = []
    for (mass, pos), (body, y) in cases:
        for q, side in enumerate(('left', 'right')):
            cal = [0, 2 - q]
            h = (H[cal] / scale[:, None]).reshape(-1, 10)
            residual = ((body[cal] - b0[cal]) / scale).ravel()
            delta = predict(h, Q[q].reshape(-1, 10), residual, inertia_vector(mass, pos, BOX))
            target = integrate_command_window(np.tile(COMMANDS[q+1], (40, 1)), np.arange(41)*20_000_000)
            error = (y[q, 0] - target) / TOL
            scores = {key: score(responses(y0)[q] + value.reshape(-1, 3), responses(y)[q], error)
                      for key, value in delta.items()}
            result.append(dict(mass=mass, position=pos, holdout=side, scores=scores))
    (OUT/'cases.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    summary = {}
    for m in sorted({row['mass'] for row in result}):
        group = [r['scores'] for r in result if r['mass'] == m]
        summary[m] = {}
        for key in group[0]:
            metrics = {k: float(np.mean([g[key][k] for g in group if g[key][k] is not None]))
                       for k in group[0][key] if k not in ('selected_id', 'best_id') and any(g[key][k] is not None for g in group)}
            metrics['hits'] = sum(g[key]['selected_id'] == g[key]['best_id'] for g in group)
            summary[m][key] = metrics
            print(m, key, {k: round(v, 4) for k,v in metrics.items()}, flush=True)
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


def main():
    torch.set_num_threads(1)
    ensure_registries()
    OUT.mkdir(exist_ok=True)
    files = json.loads((ROOT/'outputs/gerono/reference_native08_20261212_045316/preflight.json').read_text())['base_files']
    cfg = SimpleNamespace(source_overrides=[], pose_source='simulation', payload_kg=0.)
    node = ev._configuration(cfg, ROOT, files, 0)
    node.path_following.deployment_gait_frequency_hz = 1.5
    OmegaConf.update(node, 'path_following.learning.online.wm_ensemble_size', 1, force_add=True)
    with ev._session(node, files, ROOT, 'cpu', None, 0) as s, torch.inference_mode():
        ctl = s.controller
        assert ctl is not None
        ctl.freeze_for_evaluation()
        u = ctl.updater
        base = u.actor_snapshot()[1].clone()
        policies = [base]
        for seed in (131, 233):
            generator = torch.Generator().manual_seed(seed)
            d = torch.zeros_like(base)
            offset = 0
            for name in u.layout.names:
                n = u._live_actor[name].numel()
                if name.endswith('_B.weight'):
                    d[offset:offset+n].normal_(generator=generator)
                offset += n
            d.mul_(u.config.max_step_norm / d.norm())
            policies.extend([base+d, base-d])
        assert torch.isfinite(torch.stack(policies)).all()
        playback = ctl.playback
        playback.future_transform = lambda query: query.planner_future
        s.bind_controller(playback)
        for _ in range(80):
            s.set_external_command(COMMANDS[:1])
            s.step_once()
            ev._load_check(s, 0.)
        origin = branches._capture(s)
        basis = InertiaBasis(s.env._backend)
        def measure(label, change):
            start = time.monotonic()
            data = capture(s, origin, playback, u, policies, basis, change)
            np.savez(OUT/f'{label}.npz', body=data[0], motion=data[1])
            print(label, round(time.monotonic()-start, 2), flush=True)
            return data
        try:
            nominal = measure('nominal', np.zeros(10))
            plus, minus = [], []
            for i, direction in enumerate(np.diag(EPS)):
                plus.append(measure(f'plus{i}', direction))
                minus.append(measure(f'minus{i}', -direction))
            H, Q = sensitivities(plus, minus)
            pos = np.stack([responses(y) for _, y in plus]) - responses(nominal[1])
            neg = np.stack([responses(y) for _, y in minus]) - responses(nominal[1])
            print('Q even/odd norm ratio:', np.linalg.norm(pos+neg)/np.linalg.norm(pos-neg), flush=True)
            print('Q opposite sign fraction:', np.mean(pos*neg < 0), flush=True)
            np.savez(OUT/'basis.npz', H=H, Q=Q, eps=EPS, policies=torch.stack(policies).numpy(), commands=COMMANDS)
            assert np.isfinite(H).all() and np.isfinite(Q).all() and np.linalg.norm(H)*np.linalg.norm(Q) > 0
            cases = []
            for pos in ([.004,.22,.15], [.004,-.22,.15], [.004,0.,.15], [.16,0.,.15], [-.16,0.,.15]):
                for mass in (.3, 3.):
                    change = (mass, pos)
                    cases.append((change, measure(f'load{len(cases)}', change)))
            evaluate(nominal, H, Q, cases)
        finally:
            u.layout.copy_to_(u._live_actor, base)
            branches._restore(s, origin)
            basis.set_inertia(np.zeros(10))
            s.bind_controller(ctl)


if __name__ == '__main__':
    main()
