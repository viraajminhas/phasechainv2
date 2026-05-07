"""LungAdapter modules for AST (Xiao et al., Interspeech 2024).

Two adapter types injected into each AST encoder block:

  AttentionAdapter (after MHSA):
      down-FC (D -> h)
      -> 3 parallel depthwise Conv1d (kernels 3, 5, 7) averaged
      -> 1x1 pointwise Conv
      -> GELU
      -> up-FC (h -> D)
      with hidden dim h = 16 by default

  ResAdapter (parallel to MLP block):
      down-FC (D -> floor(D * ratio))
      -> GELU
      -> up-FC back to D
      with bottleneck ratio = 0.15 by default

Together these capture multi-scale temporal envelopes (the kernels 3/5/7 see
different time-window widths of crackle / wheeze) that pure low-rank LoRA
cannot. Reported ICBHI score: 62.40 with 2.48M trainable params, beating
Patch-Mix CL at fewer params.

The wiring is monkey-patched into each ASTLayer's forward by
apply_lung_adapter_to_ast(). Base AST weights are frozen.
"""

from __future__ import annotations
import types
from typing import Tuple

import torch
import torch.nn as nn


class AttentionAdapter(nn.Module):
    """Down-Conv-Up adapter applied after MHSA output.

    Input shape: [B, T, D]. T is the AST patch sequence length (1214 patches
    plus 2 special tokens for AST 10.24s @ 16 kHz).
    """

    def __init__(self, d_model: int, hidden_dim: int = 16):
        super().__init__()
        self.down = nn.Linear(d_model, hidden_dim)
        # Three depthwise (groups=hidden_dim) Conv1d's with multiscale kernels
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.conv5 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=hidden_dim)
        self.conv7 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3, groups=hidden_dim)
        self.pointwise = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden_dim, d_model)
        # Init up-projection to zero so adapter starts as identity
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x)                              # [B, T, h]
        h_t = h.transpose(1, 2)                       # [B, h, T]
        h_conv = (self.conv3(h_t) + self.conv5(h_t) + self.conv7(h_t)) / 3.0
        h_conv = self.pointwise(h_conv)
        h = h_conv.transpose(1, 2)                    # [B, T, h]
        h = self.act(h)
        return self.up(h)                             # [B, T, D]


class ResAdapter(nn.Module):
    """Bottleneck FFN adapter run in parallel with the MLP block."""

    def __init__(self, d_model: int, bottleneck_ratio: float = 0.15):
        super().__init__()
        hidden = max(int(d_model * bottleneck_ratio), 8)
        self.down = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden, d_model)
        # Init up to zero so adapter starts as identity
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(x)))


def _unwrap_to_tensor(x):
    """Recursively peel tuples / dataclasses / dicts to get the underlying tensor."""
    seen = 0
    while seen < 8:        # bounded loop
        if torch.is_tensor(x):
            return x
        if isinstance(x, tuple):
            x = x[0]
        elif hasattr(x, 'last_hidden_state'):
            x = x.last_hidden_state
        elif isinstance(x, dict):
            for k in ('last_hidden_state', 'hidden_states', 'output'):
                if k in x:
                    x = x[k]
                    break
            else:
                raise ValueError(f'Could not extract tensor from dict with keys {list(x.keys())}')
        else:
            raise ValueError(f'Could not extract tensor from {type(x)!r}')
        seen += 1
    raise ValueError('Tensor unwrap exceeded depth limit')


def _patched_ast_layer_forward(self, hidden_states, *args, **kwargs):
    """ASTLayer forward with LungAdapter hooks injected.

    Designed for transformers 5.x where ASTLayer.forward only takes
    hidden_states. Extra positional/kwargs args are accepted (for
    backwards compat with 4.x callers like `head_mask`, `output_attentions`)
    but ignored when calling the attention/output submodules.
    """
    norm_in = self.layernorm_before(hidden_states)
    self_attention_outputs = self.attention(norm_in)

    # Robustly extract the attention output tensor
    attention_output = _unwrap_to_tensor(self_attention_outputs)
    # Preserve any auxiliary outputs (attentions, etc.) if present
    if isinstance(self_attention_outputs, tuple):
        outputs = self_attention_outputs[1:]
    else:
        outputs = ()

    # AttentionAdapter contribution
    attention_output = attention_output + self._attn_adapter(attention_output)

    # Residual
    hidden_states = attention_output + hidden_states

    # MLP block (pre-norm)
    layer_norm_after = self.layernorm_after(hidden_states)
    mlp_intermediate = self.intermediate(layer_norm_after)
    # `output` in 4.x takes (intermediate_output, residual_input);
    # in 5.x it might take just (intermediate_output) and apply residual outside
    try:
        mlp_output = self.output(mlp_intermediate, hidden_states)
    except TypeError:
        mlp_output = self.output(mlp_intermediate)
        if mlp_output.shape == hidden_states.shape:
            mlp_output = mlp_output + hidden_states

    # ResAdapter parallel to MLP (operating on the same pre-norm input)
    mlp_output = mlp_output + self._res_adapter(layer_norm_after)

    return (mlp_output,) + outputs


def apply_lung_adapter_to_ast(
    ast_model: nn.Module,
    attn_adapter_dim: int = 16,
    res_adapter_ratio: float = 0.15,
) -> Tuple[int, int]:
    """Inject AttentionAdapter + ResAdapter into every AST encoder block.

    Freezes all base AST weights, leaving only the adapter params trainable.

    Returns (n_layers_patched, n_trainable_params).
    """
    # Freeze base weights
    for p in ast_model.parameters():
        p.requires_grad = False

    n_patched = 0
    for layer in ast_model.encoder.layer:
        d_model = layer.attention.attention.query.in_features
        # Adapter modules become attributes of the layer (Lightning still tracks them)
        layer._attn_adapter = AttentionAdapter(d_model, hidden_dim=attn_adapter_dim)
        layer._res_adapter = ResAdapter(d_model, bottleneck_ratio=res_adapter_ratio)
        # Bind the patched forward as a method
        layer.forward = types.MethodType(_patched_ast_layer_forward, layer)
        n_patched += 1

    n_trainable = sum(p.numel() for p in ast_model.parameters() if p.requires_grad)
    return n_patched, n_trainable


if __name__ == '__main__':
    """Smoke test."""
    import math
    torch.manual_seed(0)
    d_model = 768
    attn_a = AttentionAdapter(d_model, hidden_dim=16)
    res_a = ResAdapter(d_model, bottleneck_ratio=0.15)
    print(f'AttentionAdapter params: {sum(p.numel() for p in attn_a.parameters())}')
    print(f'ResAdapter params:       {sum(p.numel() for p in res_a.parameters())}')

    x = torch.randn(2, 100, d_model)
    out_attn = attn_a(x)
    out_res = res_a(x)
    print(f'AttentionAdapter out shape: {tuple(out_attn.shape)} (expect [2, 100, 768])')
    print(f'ResAdapter out shape:       {tuple(out_res.shape)}')
    print(f'AttentionAdapter init norm: {out_attn.norm().item():.4f} (should be ~0)')
    print(f'ResAdapter init norm:       {out_res.norm().item():.4f} (should be ~0)')
