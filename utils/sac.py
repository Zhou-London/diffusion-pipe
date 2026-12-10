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

SELECTIVE_MODE = 'selective'
SELECTIVE_MIN_LEVEL = 1
SELECTIVE_MAX_LEVEL = 6
MIN_HEAVY_GEMM_DIM = 512

# Priority ranks (1 = highest compute saved per byte of VRAM) for `selective:N`:
# 1: self_attn SDPA  2: mlp.layer2  3: self_attn.output_proj
# 4: cross_attn.output_proj + cross_attn._fused_kv  5: cross_attn.q_proj  6: self_attn._fused_qkv
RANK_SELF_ATTN_SDPA = 1
RANK_MLP_DOWN = 2
RANK_SELF_ATTN_OUT = 3
RANK_CROSS_ATTN_OUT = 4
RANK_CROSS_ATTN_KV = 4
RANK_CROSS_ATTN_Q = 5
RANK_SELF_ATTN_QKV = 6


def parse_selective_checkpoint_level(mode: object) -> int | None:
    if mode == SELECTIVE_MODE:
        return None
    if isinstance(mode, str) and mode.startswith(f'{SELECTIVE_MODE}:'):
        raw_level = mode.split(':', 1)[1]
        if raw_level.isdigit():
            level = int(raw_level)
            if SELECTIVE_MIN_LEVEL <= level <= SELECTIVE_MAX_LEVEL:
                return level
    raise ValueError(
        f'Unsupported selective checkpoint mode: {mode!r} '
        f'(expected {SELECTIVE_MODE!r} or {SELECTIVE_MODE}:{SELECTIVE_MIN_LEVEL}..{SELECTIVE_MAX_LEVEL})'
    )


def is_selective_checkpointing(mode: object) -> bool:
    if mode == SELECTIVE_MODE:
        return True
    if isinstance(mode, str) and mode.startswith(f'{SELECTIVE_MODE}:'):
        try:
            parse_selective_checkpoint_level(mode)
            return True
        except ValueError:
            return False
    return False


def _should_save_heavy_gemm(k: int, n: int) -> bool:
    # Depend strictly on static weight dimensions `(k, n)` so TorchDynamo never adds symbolic `m` guards.
    # 1. Never save low-rank LoRA / AdaLN bottleneck projections (`min(k, n) < 512`).
    if k < MIN_HEAVY_GEMM_DIM or n < MIN_HEAVY_GEMM_DIM:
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
    if op in _MATMUL_OPS and len(args) >= 2:
        a, b = args[0], args[1]
        if torch.is_tensor(a) and torch.is_tensor(b) and a.ndim == 2 and b.ndim == 2:
            return int(a.shape[1]), int(b.shape[1])
        return None
    # Custom rowwise FP8 GEMM (`loralake::fp8_gemm(x_2d[M, K], x_fp8, scale_x, w_fp8_fwd[N, K], ...)`)
    op_name = getattr(op, '__name__', '') or str(op)
    if 'fp8_gemm' in op_name and len(args) >= 4 and torch.is_tensor(args[3]) and args[3].ndim == 2:
        return int(args[3].shape[1]), int(args[3].shape[0])
    return None


def _is_sdpa_op(op: object) -> bool:
    if op in _SDPA_OPS:
        return True
    cached = _DYNAMIC_OP_POLICY_CACHE.get(op)
    if cached is not None:
        return cached == cp.CheckpointPolicy.MUST_SAVE
    op_name = getattr(op, '__name__', '') or str(op)
    is_sdpa = 'scaled_dot_product' in op_name or 'flash_attn' in op_name
    _DYNAMIC_OP_POLICY_CACHE[op] = (
        cp.CheckpointPolicy.MUST_SAVE if is_sdpa else cp.CheckpointPolicy.PREFER_RECOMPUTE
    )
    return is_sdpa


def _sac_policy(ctx: object, op: object, *args: object, **kwargs: object) -> cp.CheckpointPolicy:
    if _is_sdpa_op(op):
        return cp.CheckpointPolicy.MUST_SAVE
    kn = _extract_gemm_kn(op, args)
    if kn is not None and _should_save_heavy_gemm(*kn):
        return cp.CheckpointPolicy.MUST_SAVE
    return cp.CheckpointPolicy.PREFER_RECOMPUTE


def _make_ranked_policy(level: int, min_dim: int = MIN_HEAVY_GEMM_DIM):
    sdpa_calls = 0
    phase1_squares = 0

    def policy(ctx: object, op: object, *args: object, **kwargs: object) -> cp.CheckpointPolicy:
        nonlocal sdpa_calls, phase1_squares
        if _is_sdpa_op(op):
            is_self_attn = sdpa_calls == 0
            sdpa_calls += 1
            if is_self_attn and level >= RANK_SELF_ATTN_SDPA:
                return cp.CheckpointPolicy.MUST_SAVE
            return cp.CheckpointPolicy.PREFER_RECOMPUTE

        kn = _extract_gemm_kn(op, args)
        if kn is None:
            return cp.CheckpointPolicy.PREFER_RECOMPUTE
        k, n = kn
        if k < min_dim or n < min_dim:
            return cp.CheckpointPolicy.PREFER_RECOMPUTE

        if sdpa_calls == 0:
            if n > k and level >= RANK_SELF_ATTN_QKV:
                return cp.CheckpointPolicy.MUST_SAVE
            return cp.CheckpointPolicy.PREFER_RECOMPUTE

        if sdpa_calls == 1:
            if k == n:
                square_idx = phase1_squares
                phase1_squares += 1
                rank = RANK_SELF_ATTN_OUT if square_idx == 0 else RANK_CROSS_ATTN_Q
                return cp.CheckpointPolicy.MUST_SAVE if level >= rank else cp.CheckpointPolicy.PREFER_RECOMPUTE
            if n > k and level >= RANK_CROSS_ATTN_KV:
                return cp.CheckpointPolicy.MUST_SAVE
            return cp.CheckpointPolicy.PREFER_RECOMPUTE

        if k == n and level >= RANK_CROSS_ATTN_OUT:
            return cp.CheckpointPolicy.MUST_SAVE
        if k > 3 * n and level >= RANK_MLP_DOWN:
            return cp.CheckpointPolicy.MUST_SAVE
        return cp.CheckpointPolicy.PREFER_RECOMPUTE

    return policy


def selective_checkpoint_context_fn():
    return cp.create_selective_checkpoint_contexts(_sac_policy)


# Plain top-level zero-arg functions (not `functools.partial` with int kwargs):
# under `torch.compile(dynamic=True)`, TorchDynamo converts int kwargs inside `partial`
# into `SymNodeVariable`, causing a graph break at `checkpoint(..., context_fn=...)`.
def _selective_context_level_1():
    return cp.create_selective_checkpoint_contexts(_make_ranked_policy(1))


def _selective_context_level_2():
    return cp.create_selective_checkpoint_contexts(_make_ranked_policy(2))


def _selective_context_level_3():
    return cp.create_selective_checkpoint_contexts(_make_ranked_policy(3))


def _selective_context_level_4():
    return cp.create_selective_checkpoint_contexts(_make_ranked_policy(4))


def _selective_context_level_5():
    return cp.create_selective_checkpoint_contexts(_make_ranked_policy(5))


def _selective_context_level_6():
    return cp.create_selective_checkpoint_contexts(_make_ranked_policy(6))


_CONTEXT_FN_BY_LEVEL: dict[int | None, object] = {
    None: selective_checkpoint_context_fn,
    1: _selective_context_level_1,
    2: _selective_context_level_2,
    3: _selective_context_level_3,
    4: _selective_context_level_4,
    5: _selective_context_level_5,
    6: _selective_context_level_6,
}


def make_selective_checkpoint(
    use_reentrant: bool = False,
    level: int | None = None,
    min_dim: int = MIN_HEAVY_GEMM_DIM,
):
    if min_dim == MIN_HEAVY_GEMM_DIM and level in _CONTEXT_FN_BY_LEVEL:
        context_fn = _CONTEXT_FN_BY_LEVEL[level]
    else:
        def context_fn():
            policy = _sac_policy if level is None else _make_ranked_policy(level, min_dim=min_dim)
            return cp.create_selective_checkpoint_contexts(policy)

    return partial(
        cp.checkpoint,
        use_reentrant=use_reentrant,
        context_fn=context_fn,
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
