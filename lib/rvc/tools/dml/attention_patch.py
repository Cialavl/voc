"""Dynamic-shape rewrite of RVC relative attention for ONNX export (task-11).

The official infer/module/attentions.py MultiHeadAttention uses
_relative_position_to_absolute_position / _absolute_position_to_relative_position, whose
F.pad amounts and view bounds come from data-dependent Python ints (length = x.size(2)).
torch.onnx.export bakes those ints at the traced length, so the exported net_g graph is
only numerically valid at that exact T (wave1 prototype used T=198 and did not notice;
ORT CPU/DML fail with a Reshape size mismatch for any other T).

This module provides an exactly-equivalent attention forward that uses only
dynamic-shape-safe ops (matmul / gather / arange / clamp / masking) and is applied to the
model copy used for export. Equivalence to the original module is verified per frame count.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dynamic_attention(self, query, key, value, mask=None):
    """MultiHeadAttention.attention equivalent, ONNX-dynamic-shape safe.

    Forward math is identical to the official implementation; only the relative-position
    helpers are re-expressed with gather+arange instead of data-dependent pads/views.
    """
    if self.proximal_bias or self.block_length is not None:
        raise RuntimeError("dynamic attention patch only supports RVC defaults (no proximal bias/block length)")
    if self.window_size is not None and not self.heads_share:
        raise RuntimeError("dynamic attention patch assumes heads_share=True (RVC Encoder default)")

    b, d, t_s = key.size()
    t_t = query.size(2)
    query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
    key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
    value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

    scale = math.sqrt(self.k_channels)
    scores = torch.matmul(query / scale, key.transpose(-2, -1))

    if self.window_size is not None:
        window = int(self.window_size)
        # rel_all[b, h, i, m] = q_i . emb_rel_k[0, m], m in [0, 2*window]
        rel_all = torch.matmul(query / scale, self.emb_rel_k[0].transpose(-1, -2))
        positions = torch.arange(t_s, device=query.device)
        offsets = positions.view(1, -1) - positions.view(-1, 1) + window  # [t, t]
        valid = ((offsets >= 0) & (offsets <= 2 * window)).to(scores.dtype)
        gather_index = offsets.clamp(0, 2 * window).view(1, 1, t_s, t_s).expand(
            b, self.n_heads, t_s, t_s
        )
        scores_local = torch.gather(rel_all, -1, gather_index) * valid
        scores = scores + scores_local

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e4)

    p_attn = F.softmax(scores, dim=-1)
    p_attn = self.drop(p_attn)
    output = torch.matmul(p_attn, value)

    if self.window_size is not None:
        window = int(self.window_size)
        # output_rel[i, :] = sum_{r=-w..w} p_attn[i, i+r] * emb_rel_v[0, r+w]
        positions = torch.arange(t_t, device=query.device)
        out_rel = None
        for r in range(-window, window + 1):
            shifted = positions + r
            valid = ((shifted >= 0) & (shifted < t_t)).to(p_attn.dtype).view(1, 1, t_t, 1)
            safe = shifted.clamp(0, t_t - 1).view(1, 1, t_t, 1).expand(
                b, self.n_heads, t_t, 1
            )
            p_shift = torch.gather(p_attn, 3, safe)  # [b, h, t, 1]
            term = p_shift * self.emb_rel_v[0, r + window].view(1, 1, 1, self.k_channels) * valid
            out_rel = term if out_rel is None else out_rel + term
        output = output + out_rel

    output = output.transpose(2, 3).contiguous().view(b, d, t_t)
    return output, p_attn


def patch_relative_attention(model) -> int:
    """Bind dynamic_attention onto every MultiHeadAttention module; returns patched count."""
    import types

    from infer.module import attentions

    patched = 0
    for module in model.modules():
        if isinstance(module, attentions.MultiHeadAttention):
            module.attention = types.MethodType(dynamic_attention, module)
            patched += 1
    return patched
