"""Single-row ZONOS3 global attention with a fixed-capacity external KV cache."""

import coremltools as ct
import numpy as np
import torch
from coremltools.converters.mil.mil import Builder as mb, types
from gguf import GGMLQuantizationType, GGUFReader, quants
from torch import nn
from torch.nn import functional as F

from gdn import FloatWeights, rms_norm
from moe import gguf_linear

CACHE_BUCKETS = (128, 512, 2048)


class GlobalAttention(nn.Module):
    def __init__(self, weights, layer):
        super().__init__()
        c = self.config = weights.config
        prefix = f"blk.{layer}."
        for key in ("attn_gate", "attn_q", "attn_k", "attn_v", "attn_output"):
            self.register_buffer(key, weights(prefix + key + ".weight"))
        self.register_buffer("temperature", weights(prefix + "attn_temp").reshape(c.n_heads, 1))

    def forward(self, row, keys, values, bias, cos, sin):
        c = self.config
        query = F.linear(row, self.attn_q).reshape(c.n_heads, c.head_dim)
        key = F.linear(row, self.attn_k).reshape(c.n_kv_heads, c.head_dim)
        value = F.linear(row, self.attn_v).reshape(c.n_kv_heads, 1, c.head_dim)
        query = self.rotate(rms_norm(query, c.qk_eps) * self.temperature, cos, sin)
        key = self.rotate(rms_norm(key, c.qk_eps), cos, sin).unsqueeze(1)

        # The last column is this row. The preceding columns reserve cache space.
        # Group the query heads so each KV head serves its own query heads.
        keys = torch.cat((keys, key), dim=1)
        values = torch.cat((values, value), dim=1)
        group = c.n_heads // c.n_kv_heads
        grouped = query.reshape(c.n_kv_heads, group, c.head_dim)
        scores = torch.matmul(grouped, keys.transpose(1, 2)) * c.head_dim**-0.5 + bias
        result = torch.matmul(torch.softmax(scores, dim=-1), values).reshape(c.n_heads, c.head_dim)
        gate = F.linear(row, self.attn_gate).sigmoid().reshape(c.n_heads, 1)
        mixed = F.linear((result * gate).reshape(1, -1), self.attn_output)
        return mixed, query, key, value

    @staticmethod
    def rotate(x, cos, sin):
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def export_projection(weights_path, config, path):
    reader = GGUFReader(str(weights_path))
    weight = next(tensor for tensor in reader.tensors if tensor.name == "output.weight")
    # The official MLX PTQ path also packs the F16 output matrix as Q8_0.
    if weight.tensor_type == GGMLQuantizationType.F16:
        blocks = quants.quantize(weight.data.astype(np.float32), GGMLQuantizationType.Q8_0)
        weight = weight._replace(data=blocks, tensor_type=GGMLQuantizationType.Q8_0)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, config.dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def projection(row):
        return mb.identity(x=gguf_linear(row, weight), name="output")

    model = ct.convert(
        projection, source="milinternal", convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT32, skip_model_load=True,
    )
    model.short_description = "ZONOS3 audio-code projection using release PTQ runtime weights"
    model.save(str(path))


def cache_inputs(c, position, keys, values, capacity):
    if position >= capacity:
        raise ValueError(f"Position {position} does not fit capacity {capacity}")
    padded_keys = np.zeros((c.n_kv_heads, capacity - 1, c.head_dim), dtype=np.float16)
    padded_values = np.zeros_like(padded_keys)
    if position:
        padded_keys[:, :position] = keys[:, :position]
        padded_values[:, :position] = values[:, :position]
    bias = np.full((1, 1, capacity), -1e4, dtype=np.float16)
    bias[..., :position] = 0
    bias[..., -1] = 0
    phase = position * c.rope_theta ** (-np.arange(0, c.head_dim, 2, dtype=np.float64) / c.head_dim)
    return dict(keys=padded_keys, values=padded_values, bias=bias,
                cos=np.cos(phase).astype(np.float16), sin=np.sin(phase).astype(np.float16))


def convert(module, inputs, output_names):
    input_tensors = tuple(torch.from_numpy(value.astype(np.float32)) for value in inputs.values())
    with torch.no_grad():
        traced = torch.jit.trace(module.eval(), input_tensors)
    return ct.convert(
        traced,
        inputs=[ct.TensorType(name=name, shape=value.shape, dtype=np.float16) for name, value in inputs.items()],
        outputs=[ct.TensorType(name=name, dtype=np.float16) for name in output_names],
        minimum_deployment_target=ct.target.iOS16,
        convert_to="mlprogram",
        skip_model_load=True,
    )


def export(weights_path, destination, buckets, include_head):
    weights = FloatWeights(weights_path)
    c = weights.config
    destination.mkdir(parents=True, exist_ok=True)
    row = np.zeros((1, c.dim), dtype=np.float16)
    for layer in c.attention_layers:
        attention = GlobalAttention(weights, layer)
        for capacity in buckets:
            inputs = dict(row=row, **cache_inputs(c, 0, None, None, capacity))
            model = convert(attention, inputs, ("mixed", "query", "key", "value"))
            model.short_description = f"ZONOS3 global attention, layer {layer}, {capacity} positions"
            model.save(str(destination / f"attention_{layer}_{capacity}.mlpackage"))
    if include_head:
        export_projection(weights_path, c, destination / "projection.mlpackage")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cache", nargs="+", type=int, choices=CACHE_BUCKETS, default=list(CACHE_BUCKETS))
    parser.add_argument("--logit-head", action="store_true")
    args = parser.parse_args()
    export(args.weights, args.destination, args.cache, args.logit_head)
