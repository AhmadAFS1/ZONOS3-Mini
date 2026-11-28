"""Core ML feed-forward graphs for the released ZONOS3-Mini GGUF."""

from __future__ import annotations

import numpy as np
from coremltools.converters.mil.mil import Builder as mb, types
from gguf import GGMLQuantizationType, quants


def row_shape(tensor):
    """GGUF dimensions are stored in the reverse of NumPy row order."""
    return tuple(int(dimension) for dimension in reversed(tensor.shape))


def gguf_dense(tensor, dtype):
    """Load one release tensor at the requested compute precision."""
    data = quants.dequantize(tensor.data, tensor.tensor_type).reshape(row_shape(tensor))
    return data.astype(dtype, copy=False)


def gguf_weight(tensor, dtype):
    """Represent GGML's signed Q4_0/Q8_0 values as Core ML blockwise constants."""
    kind = tensor.tensor_type
    if kind not in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0):
        return gguf_dense(tensor, dtype)

    shape = row_shape(tensor)
    block_count = shape[-1] // 32
    is_int4 = kind == GGMLQuantizationType.Q4_0
    block_width = 18 if is_int4 else 34
    blocks = tensor.data.reshape(*shape[:-1], block_count, block_width)
    scales = np.ascontiguousarray(blocks[..., :2]).view("<f2")[..., 0].astype(dtype, copy=False)
    if is_int4:
        nibbles = blocks[..., 2:]
        values = np.empty((*blocks.shape[:-1], 32), dtype=np.int8)
        values[..., :16] = nibbles & 15
        values[..., 16:] = nibbles >> 4
        values -= 8
        values = values.reshape(shape).view(types.np_int4_dtype)
    else:
        values = np.ascontiguousarray(blocks[..., 2:]).view(np.int8).reshape(shape)
    return mb.constexpr_blockwise_shift_scale(data=values, scale=scales)


def _precision(x):
    return np.float16 if x.dtype == types.fp16 else np.float32


def gguf_linear(x, tensor):
    return mb.linear(x=x, weight=gguf_weight(tensor, _precision(x)))


def _silu(x):
    return mb.mul(x=x, y=mb.sigmoid(x=x))


def dense_ffn(x, tensors, layer=0):
    """The first block uses a dense SwiGLU instead of expert routing."""
    prefix = f"blk.{layer}."
    gate = gguf_linear(x, tensors[prefix + "ffn_gate.weight"])
    up = gguf_linear(x, tensors[prefix + "ffn_up.weight"])
    return gguf_linear(mb.mul(x=_silu(gate), y=up), tensors[prefix + "ffn_down.weight"])


def _rms_norm(x, weight, epsilon):
    mean_square = mb.reduce_mean(x=mb.square(x=x), axes=[-1], keep_dims=True)
    inverse_rms = mb.rsqrt(x=mb.add(x=mean_square, y=np.float32(epsilon)))
    return mb.mul(x=mb.mul(x=x, y=inverse_rms), y=weight)


def _expert_linear(x, tensor, choices, dtype):
    bank = gguf_weight(tensor, dtype)
    selected = mb.gather(x=bank, indices=choices, axis=0)
    return mb.matmul(x=x, y=selected, transpose_y=True)


def sparse_ffn(x, tensors, layer, epsilon, top_k=2):
    """Build the original top-k latent MoE for one row and its GGUF weights.

    The balancing bias only affects selection. Softmax uses the original,
    unbiased logits. Dynamic gather chooses the expert matrices before matmul.
    """
    if len(x.shape) != 2 or x.shape[0] != 1:
        raise ValueError(f"Sparse MoE accepts a single row, got {x.shape}")

    prefix = f"blk.{layer}."
    dtype = _precision(x)
    router_input = mb.cast(x=x, dtype="fp32") if x.dtype == types.fp16 else x
    router_input = _rms_norm(router_input, gguf_dense(tensors[prefix + "router_norm.weight"], np.float32), epsilon)
    logits = gguf_linear(router_input, tensors[prefix + "router.weight"])
    scores = mb.sub(x=logits, y=gguf_dense(tensors[prefix + "router_bias"], np.float32))
    _, choices = mb.topk(x=mb.squeeze(x=scores, axes=[0]), k=top_k, axis=0)
    mixture = mb.softmax(x=mb.gather(x=logits, indices=choices, axis=1), axis=1)

    latent = gguf_linear(x, tensors[prefix + "ffn_latent_down.weight"])
    expert_input = mb.expand_dims(x=latent, axes=[0])
    gate = _expert_linear(expert_input, tensors[prefix + "ffn_gate_exps.weight"], choices, dtype)
    up = _expert_linear(expert_input, tensors[prefix + "ffn_up_exps.weight"], choices, dtype)
    hidden = mb.mul(x=_silu(gate), y=up)
    down = _expert_linear(hidden, tensors[prefix + "ffn_down_exps.weight"], choices, dtype)
    probabilities = mb.reshape(x=mixture, shape=[top_k, 1, 1])
    down_fp32 = mb.cast(x=down, dtype="fp32") if x.dtype == types.fp16 else down
    combined = mb.reduce_sum(x=mb.mul(x=down_fp32, y=probabilities), axes=[0])
    if x.dtype == types.fp16:
        combined = mb.cast(x=combined, dtype="fp16")
    return gguf_linear(combined, tensors[prefix + "ffn_latent_up.weight"])
