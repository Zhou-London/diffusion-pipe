from functools import partial
import torch
from torch import nn
import torch.utils.checkpoint as cp


def _build_always_save_ops() -> set[object]:
    aten = torch.ops.aten
    saved: set[object] = {
        aten.mm.default,
        aten.addmm.default,
        aten.bmm.default,
    }
    for attr in (
        '_scaled_mm',
        '_int_mm',
        '_scaled_dot_product_flash_attention',
        '_scaled_dot_product_efficient_attention',
        '_scaled_dot_product_cudnn_attention',
        '_scaled_dot_product_attention_math',
        '_scaled_dot_product_fused_attention_overrideable',
    ):
        packet = getattr(aten, attr, None)
        if packet is not None and hasattr(packet, 'default'):
            saved.add(packet.default)
    return saved


_ALWAYS_SAVE_OPS = _build_always_save_ops()
_DYNAMIC_OP_POLICY_CACHE: dict[object, cp.CheckpointPolicy] = {}


def _is_large_mlp_up_projection(op: object, args: tuple[object, ...]) -> bool:
    if op is not torch.ops.aten.mm.default or len(args) < 2:
        return False
    a, b = args[0], args[1]
    if not (torch.is_tensor(a) and torch.is_tensor(b) and a.ndim == 2 and b.ndim == 2):
        return False
    m, k = a.shape
    _, n = b.shape
    # Avoid saving the massive [B*S, 4*D] MLP expansion activation before GELU;
    # keep all attention QKV/out projections, cross-attn KV, MLP down-proj, and LoRA projections saved.
    return m > 2048 and k >= 1024 and n > 3 * k


def _sac_policy(ctx: object, op: object, *args: object, **kwargs: object) -> cp.CheckpointPolicy:
    if op in _ALWAYS_SAVE_OPS:
        if _is_large_mlp_up_projection(op, args):
            return cp.CheckpointPolicy.PREFER_RECOMPUTE
        return cp.CheckpointPolicy.MUST_SAVE
    cached = _DYNAMIC_OP_POLICY_CACHE.get(op)
    if cached is not None:
        return cached
    name = str(op)
    policy = (
        cp.CheckpointPolicy.MUST_SAVE
        if ('scaled_dot_product' in name or 'flash_attn' in name)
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
