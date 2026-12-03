"""Transfer the executed, calibrated IDM without replacing the source Planner."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import torch
from torch import nn

from .adaptation import FADALoRALinear, FADALoRAQVMultiheadAttention
from .adaptation_checkpoint import load_fada_adapted_checkpoint


FORMAT = "fada_frozen_idm/v1"


def checkpoint_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def _folded_idm_state(idm: nn.Module):
    dense = copy.deepcopy(idm).cpu().eval()
    for name, module in list(dense.named_modules()):
        if isinstance(module, FADALoRALinear):
            module.base.weight.copy_(module.weight)
        elif isinstance(module, FADALoRAQVMultiheadAttention):
            q, _, v = module.base.in_proj_weight.chunk(3)
            q.addmm_(module.lora_q_B.weight, module.lora_q_A.weight, alpha=module.scaling)
            v.addmm_(module.lora_v_B.weight, module.lora_v_A.weight, alpha=module.scaling)
        else:
            continue
        prefix, _, child = name.rpartition('.')
        setattr(dense.get_submodule(prefix), child, module.base)
    return dense.state_dict()


def export_frozen_tracker(path: Path, controller, source_checkpoint: Path) -> None:
    """Called only on explicitly requested export from completed OAT playback."""
    from .online_controller import OnlineAdaptationController

    if not isinstance(controller, OnlineAdaptationController) or not controller.updater.optimizer.state:
        raise ValueError('cannot export calibrated Tracker: no completed OAT update')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(format=FORMAT, source_checkpoint_sha256=checkpoint_digest(source_checkpoint),
                    idm=_folded_idm_state(controller.policy.idm)), tmp)
    tmp.replace(path)


def bind_frozen_tracker(idm: nn.Module, path: Path, source_sha256: str) -> None:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('source_checkpoint_sha256') != source_sha256:
        raise ValueError('calibrated Tracker belongs to a different source policy')
    if payload.get('format') == FORMAT:
        state = payload['idm']
    elif str(payload.get('schema_version', '')).startswith('fada-adapted/'):
        if not payload.get('completed_steps'):
            raise ValueError('calibrated Tracker has no completed adaptation steps')
        del payload
        state = _folded_idm_state(load_fada_adapted_checkpoint(path, device='cpu').policy.idm)
    else:
        raise ValueError('expected a frozen IDM export or a FADA adapted checkpoint')
    idm.load_state_dict(state, strict=True)
    idm.eval().requires_grad_(False)
