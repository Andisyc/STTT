"""Absolute, per-example edits of the legacy FADA Planner (never the Tracker).

Row-major layout: FiLM beta weights [6,128] for layer 1 then layer 0,
followed in encoder order by Q then V, each A[2,128] then B[128,2].
Command offsets live in the command schedule, not in the edit vector.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from unilab.algos.torch.distill.fada.adaptation import FADALoRAQVMultiheadAttention
from unilab.algos.torch.distill.fada.model import FADAPlanner, FADAPlannerIDMPolicy

from .planner_film import film_features


_HIDDEN = 128
_RANK = 2
_FILM = 6 * _HIDDEN
_LORA_START = 2 * _FILM
_FACTOR = _RANK * _HIDDEN


def edit_width(policy: FADAPlannerIDMPolicy) -> int:
    if (not isinstance(policy, FADAPlannerIDMPolicy) or not isinstance(policy.planner, FADAPlanner)
            or policy.planner.config.hidden_dim != _HIDDEN or policy.planner.config.history_length != 30
            or policy.planner.config.command_dim != 3 or len(policy.planner.encoder.layers) < 2):
        raise ValueError('paired edits require the legacy 30-token, 128-wide FADA Planner')
    return _LORA_START + len(policy.planner.encoder.layers) * 4 * _FACTOR


def blank_edit(policy: FADAPlannerIDMPolicy) -> torch.Tensor:
    return torch.zeros(edit_width(policy), dtype=torch.float32, device='cpu')


def edit_mask(policy: FADAPlannerIDMPolicy, kind: int) -> torch.Tensor:
    """CPU coordinates for layer-1 FiLM, layer-0 FiLM, command, or all-layer LoRA."""
    mask = torch.zeros(edit_width(policy), dtype=torch.bool, device='cpu')
    if kind in (0, 1):
        mask[kind * _FILM:(kind + 1) * _FILM] = True
    elif kind == 3:
        mask[_LORA_START:] = True
    elif kind != 2:
        raise ValueError(f'unknown paired edit kind {kind}')
    return mask


def initialize_edit(policy: FADAPlannerIDMPolicy, kind: int, generator: torch.Generator) -> torch.Tensor:
    """Zero effect, with the same A initialization as FADA Q/V LoRA for kind 3."""
    edit = blank_edit(policy)
    if kind == 3:
        bound = _HIDDEN ** -.5
        edit[_LORA_START:].view(-1, 2, _FACTOR)[:, 0].uniform_(-bound, bound, generator=generator)
    elif kind not in (0, 1, 2):
        raise ValueError(f'unknown paired edit kind {kind}')
    return edit


class _EditedAttention(nn.Module):
    # Like FADALoRAQVMultiheadAttention, keep TransformerEncoderLayer from
    # bypassing forward via its fused, shared-weight inference path.
    batch_first = True
    in_proj_bias = None

    def __init__(self, attention: nn.Module, factors: torch.Tensor):
        super().__init__()
        # nominal_session checks that its injected adapters have zero B.
        base = attention.base if isinstance(attention, FADALoRAQVMultiheadAttention) else attention
        if (not isinstance(base, nn.MultiheadAttention) or not base.batch_first or base.embed_dim != _HIDDEN
                or base.in_proj_weight is None or base.bias_k is not None or base.bias_v is not None
                or base.add_zero_attn):
            raise ValueError('expected legacy packed self-attention')
        self.base = base
        self.factors = factors

    def forward(self, query, key, value, *, attn_mask=None, key_padding_mask=None,
                need_weights=True, is_causal=False):
        if (key is not query or value is not query or attn_mask is not None or key_padding_mask is not None
                or need_weights or is_causal or query.shape != (len(self.factors), 30, _HIDDEN)):
            raise ValueError('expected unmasked legacy Planner self-attention')
        base = self.base
        batch, tokens, width = query.shape
        q, k, v = F.linear(query, base.in_proj_weight, base.in_proj_bias).chunk(3, dim=-1)

        def project(x, factors):
            a = factors[:, 0].view(batch, _RANK, width)
            b = factors[:, 1].view(batch, width, _RANK)
            # alpha / rank = 2 / 2. Never materialize a batched dense weight.
            return x + query.bmm(a.transpose(1, 2)).bmm(b.transpose(1, 2))

        def heads(x):
            return x.view(batch, tokens, base.num_heads, width // base.num_heads).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            heads(project(q, self.factors[:, 0])), heads(k), heads(project(v, self.factors[:, 1])),
            dropout_p=base.dropout if base.training else 0.,
        )
        return base.out_proj(attended.transpose(1, 2).reshape(batch, tokens, width)), None


def _film_hook(shifts: torch.Tensor):
    tick = 0

    def add_beta(_module, _inputs, hidden):
        nonlocal tick
        if tick >= shifts.shape[1] or hidden.shape != (len(shifts), 30, _HIDDEN):
            raise ValueError('unexpected number or shape of legacy Planner queries')
        tick += 1
        return hidden + shifts[:, tick - 1:tick]

    return add_beta


@contextmanager
def apply_edits(policy: FADAPlannerIDMPolicy, commands: torch.Tensor, edits: torch.Tensor) -> Iterator[None]:
    """Bind one absolute edit per row for exactly T batched Planner queries."""
    if (commands.ndim != 3 or commands.shape[-1] != 3 or edits.shape != (len(commands), edit_width(policy))
            or commands.device != edits.device or commands.dtype != edits.dtype):
        raise ValueError('expected matching commands [B,T,3] and Planner edits [B,D]')
    batch, ticks, _ = commands.shape
    layers = policy.planner.encoder.layers
    factors = edits[:, _LORA_START:].view(batch, len(layers), 2, 2, _FACTOR)
    differentiable = torch.is_grad_enabled() and edits.requires_grad
    consumed = 0

    def count_query(_module, inputs):
        nonlocal consumed
        if consumed >= ticks or inputs[0].shape != (batch, 30, _HIDDEN):
            raise ValueError('unexpected number or shape of legacy Planner queries')
        consumed += 1

    with ExitStack() as stack:
        stack.callback(policy.planner.encoder.register_forward_pre_hook(count_query).remove)
        # Preserve the original attention path for untouched/FiLM-only playback.
        # A trainable zero B must still participate in autograd.
        if differentiable or torch.count_nonzero(factors[..., 1, :]):
            for index, layer in enumerate(layers):
                original = layer.self_attn
                layer.self_attn = _EditedAttention(original, factors[:, index])
                stack.callback(setattr, layer, 'self_attn', original)
        features = None
        for kind, index in enumerate((1, 0)):
            weights = edits[:, kind * _FILM:(kind + 1) * _FILM].view(batch, 6, _HIDDEN)
            if not differentiable and not torch.count_nonzero(weights):
                continue
            if features is None:
                features = film_features(commands)
            hook = _film_hook(features.bmm(weights))
            stack.callback(layers[index].register_forward_hook(hook).remove)
        yield
        if consumed != ticks:
            raise RuntimeError('Planner did not consume the supplied edit schedule')
