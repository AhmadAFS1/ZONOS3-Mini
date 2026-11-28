"""Fixed-shape Core ML export modules for ZONOS3's one-row gated delta network."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from gguf import quants
from torch import nn
from zonos3_mlx.gguf_io import GGUFFile
from zonos3_mlx.models.lm import LMConfig


class FloatWeights:
    """A memory-mapped GGUF reader that materializes only the requested tensors."""

    def __init__(self, path):
        self.file = GGUFFile(path)
        self.config = LMConfig.from_gguf(self.file)
        self.tensors = {tensor.name: tensor for tensor in self.file.reader.tensors}

    def __call__(self, name):
        tensor = self.tensors[name]
        values = quants.dequantize(tensor.data, tensor.tensor_type)
        values = np.array(values.reshape(self.file.shape(name)), dtype=np.float32, copy=True)
        return torch.from_numpy(values)


def rms_norm(x, epsilon, weight=None):
    y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon)
    return y if weight is None else y * weight


class GatedDelta(nn.Module):
    """GDN mixer for one row. State is [heads, value, key] and [channels, kernel - 1]."""

    def __init__(self, weights, config, layer):
        super().__init__()
        if not config.uses_gdn(layer):
            raise ValueError(f"Layer {layer} uses global attention")
        self.heads = config.gdn_heads
        self.head_dim = config.gdn_head_dim
        self.kernel = config.gdn_kernel
        self.inner = self.heads * self.head_dim
        self.channels = 3 * self.inner
        prefix = f"blk.{layer}."
        for name, gguf_name in (
            ("input_weight", "gdn_in.weight"),
            ("convolution", "gdn_conv.weight"),
            ("decay_log", "gdn_A_log"),
            ("decay_bias", "gdn_dt_bias"),
            ("output_norm", "gdn_norm.weight"),
            ("output_weight", "attn_output.weight"),
        ):
            self.register_buffer(name, weights(prefix + gguf_name))

    def forward(self, hidden, recurrent_state, conv_history):
        projection = F.linear(hidden, self.input_weight)
        qkv, gate, decay_input, beta_input = projection.split(
            [self.channels, self.inner, self.heads, self.heads], dim=-1
        )
        current = qkv.transpose(0, 1)
        sequence = torch.cat((conv_history, current), dim=1)
        conv = F.silu((sequence * self.convolution).sum(dim=-1))
        next_history = torch.cat((conv_history[:, 1:], current), dim=1)

        query = conv[: self.inner].reshape(self.heads, self.head_dim)
        key = conv[self.inner : 2 * self.inner].reshape(self.heads, self.head_dim)
        value = conv[2 * self.inner :].reshape(self.heads, self.head_dim)
        # Rescale before squaring. Several prompt rows have Q/K energy below the FP16 normal range.
        # The factor cancels analytically, including its square in the epsilon term.
        query = query * 16.0
        key = key * 16.0
        # Explicit square root/division avoids an incorrect Core ML reciprocal-square-root fusion.
        query_norm = torch.sqrt(query.square().sum(dim=-1, keepdim=True) + 0.000256)
        key_norm = torch.sqrt(key.square().sum(dim=-1, keepdim=True) + 0.000256)
        normalized_query = query / query_norm
        normalized_key = key / key_norm
        decay = torch.exp(-self.decay_log.exp() * F.softplus(decay_input[0] + self.decay_bias))
        beta = beta_input[0].sigmoid()

        decayed = recurrent_state * decay[:, None, None]
        prediction = (decayed * normalized_key[:, None, :]).sum(dim=-1)
        delta = beta[:, None] * (value - prediction)
        updated = decayed + delta[:, :, None] * normalized_key[:, None, :]
        result = (updated * (normalized_query * self.head_dim**-0.5)[:, None, :]).sum(dim=-1)
        normalized = rms_norm(result, 1e-5, self.output_norm)
        gated = normalized * F.silu(gate.reshape(self.heads, self.head_dim))
        return F.linear(gated.reshape(1, self.inner), self.output_weight), updated, next_history


class FirstBlock(nn.Module):
    """The real first block: embedding RMS, GDN, then a two-source AttnRes and dense SwiGLU."""

    def __init__(self, weights):
        super().__init__()
        config = weights.config
        self.epsilon = config.norm_eps
        self.mixer = GatedDelta(weights, config, 0)
        for name, gguf_name in (
            ("attention_norm", "blk.0.attn_norm.weight"),
            ("feed_forward_norm", "blk.0.ffn_norm.weight"),
            ("up", "blk.0.ffn_up.weight"),
            ("gate", "blk.0.ffn_gate.weight"),
            ("down", "blk.0.ffn_down.weight"),
        ):
            self.register_buffer(name, weights(gguf_name))
        self.register_buffer("route_query", weights("attnres_q.weight")[1])

    def forward(self, embedding, recurrent_state, conv_history):
        source = rms_norm(embedding, self.epsilon)
        attention_input = rms_norm(source, self.epsilon, self.attention_norm)
        attention, next_state, next_history = self.mixer(attention_input, recurrent_state, conv_history)
        bank = torch.stack((source, attention), dim=0)
        scores = (rms_norm(bank, self.epsilon) * self.route_query).sum(dim=-1)
        mixed = (bank * scores.softmax(dim=0).unsqueeze(-1)).sum(dim=0)
        feed_forward_input = rms_norm(mixed, self.epsilon, self.feed_forward_norm)
        feed_forward = F.linear(
            F.linear(feed_forward_input, self.up) * F.silu(F.linear(feed_forward_input, self.gate)),
            self.down,
        )
        return attention, feed_forward, next_state, next_history
