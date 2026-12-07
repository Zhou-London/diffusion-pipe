from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0


def _is_vanilla_single_lora(layer: nn.Module) -> bool:
    if not (hasattr(layer, 'base_layer') and hasattr(layer, 'lora_A') and hasattr(layer, 'lora_B')):
        return False
    active = getattr(layer, 'active_adapters', None)
    if not active or len(active) != 1:
        return False
    adapter = active[0]
    if adapter not in layer.lora_A or adapter not in layer.lora_B:
        return False
    if adapter in getattr(layer, 'lora_variant', {}):
        return False
    dropout = layer.lora_dropout[adapter]
    return isinstance(dropout, nn.Identity)


def _get_base_linear(layer: nn.Module) -> nn.Linear | None:
    base = getattr(layer, 'base_layer', layer)
    if isinstance(base, nn.Linear) and base.bias is None and not base.weight.requires_grad:
        return base
    return None


def _quantize_weight_fp8(weight_n_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precomputes rowwise-scaled forward FP8 weight [N, K] and backward FP8 weight [K, N]."""
    w_f32 = weight_n_k.detach().float()
    scale_fwd = (w_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) * (1.0 / FP8_E4M3_MAX)).t().contiguous()
    w_fp8_fwd = (w_f32 / scale_fwd.t()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()

    wt_f32 = w_f32.t().contiguous()
    scale_bwd = (wt_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) * (1.0 / FP8_E4M3_MAX)).t().contiguous()
    w_fp8_bwd = (wt_f32 / scale_bwd.t()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return w_fp8_fwd, scale_fwd, w_fp8_bwd, scale_bwd


def _quantize_activation_rowwise_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_f32 = x_2d.float()
    scale = (x_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) * (1.0 / FP8_E4M3_MAX)).contiguous()
    x_fp8 = (x_f32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return x_fp8, scale


_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {
    0: torch.bfloat16,
    1: torch.float16,
    2: torch.float32,
}


@torch.library.custom_op("loralake::fp8_gemm", mutates_args=())
def _fp8_gemm_op(
    x_2d: torch.Tensor,
    x_fp8: torch.Tensor,
    scale_x: torch.Tensor,
    w_fp8_fwd: torch.Tensor,
    scale_w_fwd: torch.Tensor,
    w_fp8_bwd: torch.Tensor,
    scale_w_bwd: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[out_dtype_code]
    return torch._scaled_mm(
        x_fp8,
        w_fp8_fwd.t(),
        scale_a=scale_x,
        scale_b=scale_w_fwd,
        out_dtype=out_dtype,
        use_fast_accum=True,
    )


@_fp8_gemm_op.register_fake
def _fp8_gemm_fake(
    x_2d: torch.Tensor,
    x_fp8: torch.Tensor,
    scale_x: torch.Tensor,
    w_fp8_fwd: torch.Tensor,
    scale_w_fwd: torch.Tensor,
    w_fp8_bwd: torch.Tensor,
    scale_w_bwd: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[out_dtype_code]
    return x_2d.new_empty((x_2d.shape[0], w_fp8_fwd.shape[0]), dtype=out_dtype)


def _fp8_gemm_setup_context(ctx, inputs, output) -> None:
    x_2d, _x_fp8, _scale_x, _wf, _sf, w_fp8_bwd, scale_w_bwd, _code = inputs
    ctx.save_for_backward(w_fp8_bwd, scale_w_bwd)
    ctx.x_dtype = x_2d.dtype


def _fp8_gemm_backward(ctx, grad_2d: torch.Tensor):
    w_fp8_bwd, scale_w_bwd = ctx.saved_tensors
    grad_dtype = ctx.x_dtype if ctx.x_dtype in _DTYPE_TO_CODE else torch.bfloat16
    g_fp8, scale_g = _quantize_activation_rowwise_fp8(grad_2d.contiguous())
    dx_2d = torch._scaled_mm(
        g_fp8,
        w_fp8_bwd.t(),
        scale_a=scale_g,
        scale_b=scale_w_bwd,
        out_dtype=grad_dtype,
        use_fast_accum=True,
    )
    if dx_2d.dtype != ctx.x_dtype:
        dx_2d = dx_2d.to(ctx.x_dtype)
    return dx_2d, None, None, None, None, None, None, None


_fp8_gemm_op.register_autograd(_fp8_gemm_backward, setup_context=_fp8_gemm_setup_context)


class _SimScaledFp8Matmul2D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        w_fp8_fwd: torch.Tensor,
        scale_w_fwd: torch.Tensor,
        w_fp8_bwd: torch.Tensor,
        scale_w_bwd: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.save_for_backward(w_fp8_bwd, scale_w_bwd)
        ctx.x_dtype = x_2d.dtype
        a_fp8, scale_a = _quantize_activation_rowwise_fp8(x_2d)
        a_deq = a_fp8.float() * scale_a
        w_deq = w_fp8_fwd.float() * scale_w_fwd.t()
        return F.linear(a_deq, w_deq).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_2d: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        w_fp8_bwd, scale_w_bwd = ctx.saved_tensors
        g_fp8, scale_g = _quantize_activation_rowwise_fp8(grad_2d)
        g_deq = g_fp8.float() * scale_g
        w_deq = w_fp8_bwd.float() * scale_w_bwd.t()
        dx_2d = F.linear(g_deq, w_deq).to(ctx.x_dtype)
        return dx_2d, None, None, None, None, None


def _scaled_fp8_linear(
    x: torch.Tensor,
    w_fp8_fwd: torch.Tensor,
    scale_w_fwd: torch.Tensor,
    w_fp8_bwd: torch.Tensor,
    scale_w_bwd: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m, k = x_2d.shape
    n = w_fp8_fwd.shape[0]
    code = _DTYPE_TO_CODE.get(out_dtype)
    if (
        x_2d.is_cuda
        and code is not None
        and m >= 16
        and (m % 16 == 0)
        and (k % 16 == 0)
        and (n % 16 == 0)
    ):
        with torch.no_grad():
            x_fp8, scale_x = _quantize_activation_rowwise_fp8(x_2d)
        out_2d = _fp8_gemm_op(x_2d, x_fp8, scale_x, w_fp8_fwd, scale_w_fwd, w_fp8_bwd, scale_w_bwd, code)
    else:
        out_2d = _SimScaledFp8Matmul2D.apply(x_2d, w_fp8_fwd, scale_w_fwd, w_fp8_bwd, scale_w_bwd, out_dtype)
    return out_2d.reshape(*orig_shape[:-1], n)


def _resolve_linear_out_dtype(x: torch.Tensor, ref_dtype: torch.dtype) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled('cuda'):
        return torch.get_autocast_dtype('cuda')
    if not x.is_cuda and torch.is_autocast_enabled('cpu'):
        return torch.get_autocast_dtype('cpu')
    return x.dtype if x.dtype.is_floating_point else ref_dtype


class Fp8FrozenLinear(nn.Module):
    """Drop-in replacement for a frozen bias-free nn.Linear (`peft_layer.base_layer`)."""

    def __init__(self, base_linear: nn.Linear) -> None:
        super().__init__()
        w = base_linear.weight.detach()
        self.out_features, self.in_features = w.shape
        self.orig_dtype = w.dtype
        self.bias = None
        w_fp8_fwd, scale_fwd, w_fp8_bwd, scale_bwd = _quantize_weight_fp8(w)
        # Zero-element placeholder keeps `.weight.device` and `.weight.dtype` valid for PEFT device helpers
        # while freeing the 2-byte/param BF16 copy (FP8 fwd + FP8 bwd = 1 + 1 = 2 bytes/param total).
        self.register_buffer('weight', torch.empty((0,), dtype=w.dtype, device=w.device), persistent=False)
        self.register_buffer('w_fp8_fwd', w_fp8_fwd, persistent=False)
        self.register_buffer('scale_w_fwd', scale_fwd, persistent=False)
        self.register_buffer('w_fp8_bwd', w_fp8_bwd, persistent=False)
        self.register_buffer('scale_w_bwd', scale_bwd, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        if self.w_fp8_fwd.dtype != torch.float8_e4m3fn:
            self.w_fp8_fwd = self.w_fp8_fwd.to(torch.float8_e4m3fn)
        if self.w_fp8_bwd.dtype != torch.float8_e4m3fn:
            self.w_fp8_bwd = self.w_fp8_bwd.to(torch.float8_e4m3fn)
        if self.scale_w_fwd.dtype != torch.float32:
            self.scale_w_fwd = self.scale_w_fwd.float()
        if self.scale_w_bwd.dtype != torch.float32:
            self.scale_w_bwd = self.scale_w_bwd.float()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = _resolve_linear_out_dtype(x, self.orig_dtype)
        return _scaled_fp8_linear(
            x,
            self.w_fp8_fwd,
            self.scale_w_fwd,
            self.w_fp8_bwd,
            self.scale_w_bwd,
            out_dtype,
        )


def _single_peft_lora_delta(layer: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    if not (hasattr(layer, 'lora_A') and hasattr(layer, 'lora_B')):
        return None
    if getattr(layer, 'disable_adapters', False) or getattr(layer, 'merged', False):
        return None
    delta: torch.Tensor | None = None
    lora_a_keys = layer.lora_A.keys()
    for active_adapter in layer.active_adapters:
        if active_adapter not in lora_a_keys:
            continue
        lora_a = layer.lora_A[active_adapter]
        lora_b = layer.lora_B[active_adapter]
        dropout = layer.lora_dropout[active_adapter]
        scaling = layer.scaling[active_adapter]
        x_cast = layer._cast_input_dtype(x, lora_a.weight.dtype)
        if active_adapter not in getattr(layer, 'lora_variant', {}):
            step = lora_b(lora_a(dropout(x_cast))) * scaling
        else:
            step = layer.lora_variant[active_adapter].forward(
                layer,
                active_adapter=active_adapter,
                x=x_cast,
                result=torch.zeros((*x.shape[:-1], lora_b.out_features), device=x.device, dtype=x_cast.dtype),
            )
        delta = step if delta is None else (delta + step)
    return delta


class FusedParallelLinear(nn.Module):
    """Fuses G bias-free frozen sibling linear projections sharing input `x` + grouped `bmm` LoRA."""

    def __init__(self, layers: list[nn.Module], fp8_matmul: bool = False) -> None:
        super().__init__()
        base_linears = [_get_base_linear(l) for l in layers]
        if any(b is None for b in base_linears):
            raise ValueError('All layers passed to FusedParallelLinear must have frozen bias-free nn.Linear bases.')
        bases = [b for b in base_linears if b is not None]
        weights = [b.weight.detach() for b in bases]
        self.out_dims = tuple(int(w.shape[0]) for w in weights)
        self.uniform_out_dim = len(set(self.out_dims)) == 1
        self.in_features = int(weights[0].shape[1])
        self.total_out = sum(self.out_dims)
        self.orig_dtype = weights[0].dtype

        # Keep module references outside `self._modules` so parameter names and state_dict are 100% unchanged.
        object.__setattr__(self, '_layers', tuple(layers))
        object.__setattr__(self, '_bases', tuple(bases))

        fused_w = torch.cat(weights, dim=0).contiguous()
        use_fp8 = (
            fp8_matmul
            and (self.in_features % 16 == 0)
            and (self.total_out % 16 == 0)
        )
        self.use_fp8 = use_fp8
        if use_fp8:
            w_fp8_fwd, scale_fwd, w_fp8_bwd, scale_bwd = _quantize_weight_fp8(fused_w)
            self.register_buffer('w_fp8_fwd', w_fp8_fwd, persistent=False)
            self.register_buffer('scale_w_fwd', scale_fwd, persistent=False)
            self.register_buffer('w_fp8_bwd', w_fp8_bwd, persistent=False)
            self.register_buffer('scale_w_bwd', scale_bwd, persistent=False)
            empty = torch.empty((0,), dtype=self.orig_dtype, device=fused_w.device)
            for b in bases:
                b.weight = nn.Parameter(empty, requires_grad=False)
        else:
            self.register_buffer('fused_weight', fused_w, persistent=False)
            # Release individual CPU storages before `.to('cuda')` runs, then rebind slice views in `_rebind_views`.
            self._rebind_views()

    def _rebind_views(self) -> None:
        if self.use_fp8:
            return
        offset = 0
        for b, dim in zip(self._bases, self.out_dims):
            b.weight.data = self.fused_weight[offset : offset + dim]
            offset += dim

    def _apply(self, fn, recurse: bool = True):
        if not self.use_fp8:
            # Temporarily point sibling base weights to a 0-element tensor on current device so parent._apply
            # never allocates duplicate full-size copies before `_fused_*._apply` moves `fused_weight`.
            empty = torch.empty((0,), dtype=self.fused_weight.dtype, device=self.fused_weight.device)
            for b in self._bases:
                b.weight.data = empty
        super()._apply(fn, recurse=recurse)
        if self.use_fp8:
            if self.w_fp8_fwd.dtype != torch.float8_e4m3fn:
                self.w_fp8_fwd = self.w_fp8_fwd.to(torch.float8_e4m3fn)
            if self.w_fp8_bwd.dtype != torch.float8_e4m3fn:
                self.w_fp8_bwd = self.w_fp8_bwd.to(torch.float8_e4m3fn)
            if self.scale_w_fwd.dtype != torch.float32:
                self.scale_w_fwd = self.scale_w_fwd.float()
            if self.scale_w_bwd.dtype != torch.float32:
                self.scale_w_bwd = self.scale_w_bwd.float()
            empty_dev = torch.empty((0,), dtype=self.orig_dtype, device=self.w_fp8_fwd.device)
            for b in self._bases:
                b.weight.data = empty_dev
        else:
            self._rebind_views()
        return self

    def _can_group_lora(self) -> bool:
        if not self.uniform_out_dim:
            return False
        layers = self._layers
        if not all(_is_vanilla_single_lora(l) for l in layers):
            return False
        if any(getattr(l, 'disable_adapters', False) or getattr(l, 'merged', False) for l in layers):
            return False
        first_adapter = layers[0].active_adapters[0]
        first_a = layers[0].lora_A[first_adapter].weight
        rank = first_a.shape[0]
        dtype = first_a.dtype
        for l in layers[1:]:
            ad = l.active_adapters[0]
            a_w = l.lora_A[ad].weight
            if a_w.shape[0] != rank or a_w.dtype != dtype or l.lora_B[ad].weight.dtype != dtype:
                return False
        return True

    def forward_concat(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fp8:
            out_dtype = _resolve_linear_out_dtype(x, self.orig_dtype)
            base_out = _scaled_fp8_linear(
                x,
                self.w_fp8_fwd,
                self.scale_w_fwd,
                self.w_fp8_bwd,
                self.scale_w_bwd,
                out_dtype,
            )
        else:
            base_out = F.linear(x, self.fused_weight)

        result_dtype = base_out.dtype
        layers = self._layers

        if self._can_group_lora():
            g = len(layers)
            out_dim = self.out_dims[0]
            adapters = [l.active_adapters[0] for l in layers]
            a_weights = [l.lora_A[ad].weight for l, ad in zip(layers, adapters)]
            b_weights = [l.lora_B[ad].weight for l, ad in zip(layers, adapters)]
            scalings = [float(l.scaling[ad]) for l, ad in zip(layers, adapters)]
            rank = a_weights[0].shape[0]

            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            m = x_2d.shape[0]
            x_lora = layers[0]._cast_input_dtype(x_2d, a_weights[0].dtype)

            a_cat = torch.cat(a_weights, dim=0)  # [G * r, K]
            h = F.linear(x_lora, a_cat).view(m, g, rank).transpose(0, 1)  # [G, M, r]
            b_t = torch.stack(b_weights, dim=0).transpose(1, 2)  # [G, r, D]
            lora_3d = torch.bmm(h, b_t)  # [G, M, D]
            if any(s != 1.0 for s in scalings):
                scale_t = lora_3d.new_tensor(scalings).view(g, 1, 1)
                lora_3d = lora_3d * scale_t
            lora_concat = lora_3d.transpose(0, 1).reshape(*orig_shape[:-1], g * out_dim)
            return (base_out + lora_concat).to(result_dtype)

        # Partial / disabled LoRA fallback: single fused base GEMM + per-branch active LoRA delta
        deltas = [_single_peft_lora_delta(l, x) for l in layers]
        if all(d is None for d in deltas):
            return base_out
        chunks = list(base_out.split(self.out_dims, dim=-1))
        for idx, d in enumerate(deltas):
            if d is not None:
                chunks[idx] = (chunks[idx] + d).to(result_dtype)
        return torch.cat(chunks, dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.forward_concat(x)
        if self.uniform_out_dim:
            return out.chunk(len(self.out_dims), dim=-1)
        return out.split(self.out_dims, dim=-1)


class FusedAdaLNModulation(nn.Module):
    """Fuses the 3 sibling AdaLN modulation branches (`self_attn`, `cross_attn`, `mlp`) in a DiT Block."""

    def __init__(self, mod_self: nn.Sequential, mod_cross: nn.Sequential, mod_mlp: nn.Sequential) -> None:
        super().__init__()
        self.two_stage = len(mod_self) == 3
        if self.two_stage:
            self.stage1 = FusedParallelLinear([mod_self[1], mod_cross[1], mod_mlp[1]], fp8_matmul=False)
            l2_layers = [mod_self[2], mod_cross[2], mod_mlp[2]]
            bases2 = [_get_base_linear(l) for l in l2_layers]
            if any(b is None for b in bases2):
                raise ValueError('AdaLN stage-2 linear layers must have frozen bias-free nn.Linear bases.')
            valid_bases2 = [b for b in bases2 if b is not None]
            w2_stack = torch.stack([b.weight.detach() for b in valid_bases2], dim=0).contiguous()  # [3, 3*D, lora_dim]
            self.out_dim = int(w2_stack.shape[1])
            self.mid_dim = int(w2_stack.shape[2])
            object.__setattr__(self, '_l2_layers', tuple(l2_layers))
            object.__setattr__(self, '_l2_bases', tuple(valid_bases2))
            self.register_buffer('fused_w2', w2_stack, persistent=False)
            self._rebind_w2_views()
        else:
            self.stage1 = FusedParallelLinear([mod_self[1], mod_cross[1], mod_mlp[1]], fp8_matmul=False)

    def _rebind_w2_views(self) -> None:
        if not self.two_stage:
            return
        for idx, b in enumerate(self._l2_bases):
            b.weight.data = self.fused_w2[idx]

    def _apply(self, fn, recurse: bool = True):
        if self.two_stage:
            empty = torch.empty((0,), dtype=self.fused_w2.dtype, device=self.fused_w2.device)
            for b in self._l2_bases:
                b.weight.data = empty
        super()._apply(fn, recurse=recurse)
        if self.two_stage:
            self._rebind_w2_views()
        return self

    def _can_group_l2_lora(self) -> bool:
        layers = self._l2_layers
        if not all(_is_vanilla_single_lora(l) for l in layers):
            return False
        if any(getattr(l, 'disable_adapters', False) or getattr(l, 'merged', False) for l in layers):
            return False
        ad0 = layers[0].active_adapters[0]
        a0 = layers[0].lora_A[ad0].weight
        rank, dtype = a0.shape[0], a0.dtype
        for l in layers[1:]:
            ad = l.active_adapters[0]
            aw = l.lora_A[ad].weight
            if aw.shape[0] != rank or aw.dtype != dtype or l.lora_B[ad].weight.dtype != dtype:
                return False
        return True

    def forward(self, emb_B_T_D: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.silu(emb_B_T_D)
        if not self.two_stage:
            c0, c1, c2 = self.stage1(h)
            return c0, c1, c2

        orig_shape = h.shape[:-1]
        m = h.numel() // h.shape[-1]
        u_concat = self.stage1.forward_concat(h)  # [..., 3 * mid_dim]
        u_3 = u_concat.reshape(m, 3, self.mid_dim).transpose(0, 1)  # [3, M, mid_dim]
        base_out = torch.bmm(u_3, self.fused_w2.transpose(1, 2))  # [3, M, out_dim]
        result_dtype = base_out.dtype

        if self._can_group_l2_lora():
            layers = self._l2_layers
            adapters = [l.active_adapters[0] for l in layers]
            a_weights = [l.lora_A[ad].weight for l, ad in zip(layers, adapters)]
            b_weights = [l.lora_B[ad].weight for l, ad in zip(layers, adapters)]
            scalings = [float(l.scaling[ad]) for l, ad in zip(layers, adapters)]

            u_lora = layers[0]._cast_input_dtype(u_3, a_weights[0].dtype)
            a_t = torch.stack(a_weights, dim=0).transpose(1, 2)  # [3, mid_dim, r]
            b_t = torch.stack(b_weights, dim=0).transpose(1, 2)  # [3, r, out_dim]
            lora_3 = torch.bmm(torch.bmm(u_lora, a_t), b_t)
            if any(s != 1.0 for s in scalings):
                lora_3 = lora_3 * lora_3.new_tensor(scalings).view(3, 1, 1)
            out_3 = (base_out + lora_3).to(result_dtype)
        else:
            out_list = [base_out[i] for i in range(3)]
            for i, l in enumerate(self._l2_layers):
                delta = _single_peft_lora_delta(l, u_3[i])
                if delta is not None:
                    out_list[i] = (out_list[i] + delta).to(result_dtype)
            out_3 = torch.stack(out_list, dim=0)

        return (
            out_3[0].reshape(*orig_shape, self.out_dim),
            out_3[1].reshape(*orig_shape, self.out_dim),
            out_3[2].reshape(*orig_shape, self.out_dim),
        )


def _wrap_single_frozen_linear_fp8(parent: nn.Module, attr_name: str) -> None:
    layer = getattr(parent, attr_name, None)
    if layer is None:
        return
    base = _get_base_linear(layer)
    if base is None:
        return
    out_f, in_f = base.weight.shape
    if (in_f % 16 != 0) or (out_f % 16 != 0):
        return
    fp8_base = Fp8FrozenLinear(base)
    if hasattr(layer, 'base_layer'):
        layer.base_layer = fp8_base
    else:
        setattr(parent, attr_name, fp8_base)


def fuse_cosmos_blocks(transformer: nn.Module, fp8_matmul: bool = False) -> None:
    """Fuses parallel frozen base projections + grouped LoRA inside all DiT Blocks (and optional FP8 GEMM)."""
    blocks = getattr(transformer, 'blocks', None)
    if blocks is None:
        return
    for block in blocks:
        # 1. Self-Attention QKV fusion (+ optional FP8)
        self_attn = getattr(block, 'self_attn', None)
        if self_attn is not None and all(
            _get_base_linear(getattr(self_attn, name, None)) is not None
            for name in ('q_proj', 'k_proj', 'v_proj')
        ):
            # Release sibling CPU base weights immediately during fusion by setting empty tensors first?
            # FusedParallelLinear extracts weights, concatenates once, and rebinds slice views (or drops BF16 for FP8).
            self_attn._fused_qkv = FusedParallelLinear(
                [self_attn.q_proj, self_attn.k_proj, self_attn.v_proj],
                fp8_matmul=fp8_matmul,
            )
            if fp8_matmul:
                _wrap_single_frozen_linear_fp8(self_attn, 'output_proj')

        # 2. Cross-Attention KV fusion (+ optional FP8 on q_proj, kv, output_proj)
        cross_attn = getattr(block, 'cross_attn', None)
        if cross_attn is not None and all(
            _get_base_linear(getattr(cross_attn, name, None)) is not None
            for name in ('k_proj', 'v_proj')
        ):
            cross_attn._fused_kv = FusedParallelLinear(
                [cross_attn.k_proj, cross_attn.v_proj],
                fp8_matmul=fp8_matmul,
            )
            if fp8_matmul:
                _wrap_single_frozen_linear_fp8(cross_attn, 'q_proj')
                _wrap_single_frozen_linear_fp8(cross_attn, 'output_proj')

        # 3. AdaLN modulation 3-way fusion (kept in BF16/FP32 since M = B*T is small)
        if all(
            hasattr(block, name)
            for name in ('adaln_modulation_self_attn', 'adaln_modulation_cross_attn', 'adaln_modulation_mlp')
        ):
            mods = (
                block.adaln_modulation_self_attn,
                block.adaln_modulation_cross_attn,
                block.adaln_modulation_mlp,
            )
            if all(_get_base_linear(m[1]) is not None for m in mods) and (
                len(mods[0]) == 2 or all(_get_base_linear(m[2]) is not None for m in mods)
            ):
                block._fused_adaln = FusedAdaLNModulation(*mods)

        # 4. MLP heavy projections FP8 conversion when fp8_matmul is enabled
        if fp8_matmul and hasattr(block, 'mlp'):
            _wrap_single_frozen_linear_fp8(block.mlp, 'layer1')
            _wrap_single_frozen_linear_fp8(block.mlp, 'layer2')
