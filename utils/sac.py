from functools import partial
import torch
from torch import nn
import torch.utils.checkpoint as cp


def _build_matmul_ops() -> set[object]:
    aten = torch.ops.aten
    ops: set[object] = {
        aten.mm.default,
        aten.addmm.default,
    }
    for attr in ('_scaled_mm', '_int_mm'):
        packet = getattr(aten, attr, None)
        if packet is not None and hasattr(packet, 'default'):
            ops.add(packet.default)
    return ops


def _build_sdpa_ops() -> set[object]:
    aten = torch.ops.aten
    ops: set[object] = set()
    for attr in (
        '_scaled_dot_product_flash_attention',
        '_scaled_dot_product_efficient_attention',
        '_scaled_dot_product_cudnn_attention',
        '_scaled_dot_product_attention_math',
        '_scaled_dot_product_fused_attention_overrideable',
    ):
        packet = getattr(aten, attr, None)
        if packet is not None and hasattr(packet, 'default'):
            ops.add(packet.default)
    return ops


_MATMUL_OPS = _build_matmul_ops()
_SDPA_OPS = _build_sdpa_ops()
_DYNAMIC_OP_POLICY_CACHE: dict[object, cp.CheckpointPolicy] = {}


def _should_save_heavy_gemm(k: int, n: int) -> bool:
    # Depend strictly on static weight dimensions `(k, n)` so TorchDynamo never adds symbolic `m` guards.
    # 1. Never save low-rank LoRA / AdaLN bottleneck projections (`min(k, n) < 512`).
    if k < 512 or n < 512:
        return False
    # 2. Never save the massive MLP expansion (`n > 3*k`, i.e. `[M, D] @ [D, 4*D]`, ~7.2 GB across 28 blocks);
    #    keep fused QKV (`n = 3*k`), square projections, Cross-Attn KV, and `mlp.layer2` (`[M, 4*D] @ [4*D, D]`) saved.
    if k >= 1536 and n > 3 * k:
        return False
    return True


def _extract_gemm_kn(op: object, args: tuple[object, ...]) -> tuple[int, int] | None:
    aten = torch.ops.aten
    if op is aten.addmm.default and len(args) >= 3:
        a, b = args[1], args[2]
        if torch.is_tensor(a) and torch.is_tensor(b) and a.ndim == 2 and b.ndim == 2:
            return int(a.shape[1]), int(b.shape[1])
        return None
    if len(args) >= 2:
        a, b = args[0], args[1]
        if torch.is_tensor(a) and torch.is_tensor(b) and a.ndim == 2 and b.ndim == 2:
            return int(a.shape[1]), int(b.shape[1])
    return None


def _sac_policy(ctx: object, op: object, *args: object, **kwargs: object) -> cp.CheckpointPolicy:
    if op in _SDPA_OPS:
        return cp.CheckpointPolicy.MUST_SAVE
    if op in _MATMUL_OPS:
        kn = _extract_gemm_kn(op, args)
        if kn is not None and _should_save_heavy_gemm(*kn):
            return cp.CheckpointPolicy.MUST_SAVE
        return cp.CheckpointPolicy.PREFER_RECOMPUTE

    # Custom rowwise FP8 GEMM (`loralake::fp8_gemm(x_2d[M, K], x_fp8, scale_x, w_fp8_fwd[N, K], ...)`)
    op_name = getattr(op, '__name__', '') or str(op)
    if 'fp8_gemm' in op_name:
        if len(args) >= 4 and torch.is_tensor(args[3]) and args[3].ndim == 2:
            n, k = int(args[3].shape[0]), int(args[3].shape[1])
            if _should_save_heavy_gemm(k, n):
                return cp.CheckpointPolicy.MUST_SAVE
        return cp.CheckpointPolicy.PREFER_RECOMPUTE

    cached = _DYNAMIC_OP_POLICY_CACHE.get(op)
    if cached is not None:
        return cached
    policy = (
        cp.CheckpointPolicy.MUST_SAVE
        if ('scaled_dot_product' in op_name or 'flash_attn' in op_name)
        else cp.CheckpointPolicy.PREFER_RECOMPUTE
    )
    _DYNAMIC_OP_POLICY_CACHE[op] = policy
    return policy


def selective_checkpoint_context_fn():
    return cp.create_selective_checkpoint_contexts(_sac_policy)


def make_selective_checkpoint(use_reentrant: bool = False):
    return partial(
        cp.checkpoint,
        use_reentrant=use_reentrant,
        context_fn=selective_checkpoint_context_fn,
    )


def wrap_layers_with_checkpointing(
    layers: list[nn.Module],
    checkpointable_layer_names: list[str] | tuple[str, ...],
    checkpoint_func,
    interval: int = 1,
) -> None:
    """Wraps matching layers' forward inside nn.Module BEFORE torch.compile() runs.

    Wrapping inside forward (rather than outside compiled modules in DeepSpeed PipelineModule)
    lets TorchDynamo compile each block once instead of twice and lets AOTAutograd fuse
    Selective Activation Checkpointing policies directly into the compiled graph.
    """
    names = set(checkpointable_layer_names)
    step = max(int(interval), 1)
    seen = 0
    for layer in layers:
        if layer.__class__.__name__ not in names:
            continue
        should_ckpt = (seen % step == 0)
        seen += 1
        if not should_ckpt:
            continue
        orig_forward = layer.forward

        def _make_wrapped(fn):
            def _wrapped_forward(inputs):
                if not torch.is_grad_enabled():
                    return fn(inputs)
                if isinstance(inputs, tuple):
                    return checkpoint_func(lambda *xs: fn(xs), *inputs)
                return checkpoint_func(fn, inputs)
            return _wrapped_forward

        layer.forward = _make_wrapped(orig_forward)
