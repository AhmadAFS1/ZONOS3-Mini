"""Run the upstream HTTP server with selected Core ML models for autoregressive decoding."""

import argparse
import collections
import json
import logging
from pathlib import Path

import coremltools as ct
import mlx.core as mx
import numpy as np

from attention import CACHE_BUCKETS, cache_inputs
from zonos3_mlx import engine
from zonos3_mlx.__main__ import main as serve_upstream
from zonos3_mlx.models.lm import Zonos3MLX, _KV_BLOCK

LOGGER = logging.getLogger(__name__)


def open_model(directory, name, compute_units):
    for suffix in (".mlmodelc", ".mlpackage"):
        path = directory / (name + suffix)
        if path.is_dir():
            if suffix == ".mlmodelc":
                return ct.models.CompiledMLModel(str(path), compute_units=compute_units)
            return ct.models.MLModel(str(path), compute_units=compute_units)
    raise FileNotFoundError(f"Missing Core ML export {directory / name}")


class CoreMLBackbone(Zonos3MLX):
    def attach(self, directory, compute_units, components, cache_buckets):
        self.native_models = {}
        self.native_calls = collections.Counter()
        self.cache_buckets = cache_buckets

        if "gdn" in components:
            gdn_dir = directory / "gdn"
            for layer in range(self.config.n_layers):
                if self.config.uses_gdn(layer):
                    name = f"gdn-{layer}"
                    check = json.loads((gdn_dir / f"{name}.json").read_text())
                    if not check.get("coreml", {}).get("CPU_ONLY", {}).get("passes"):
                        raise ValueError(f"{name} lacks a passed CPU Core ML parity test")
                    self.native_models[("gdn", layer)] = open_model(gdn_dir, name, ct.ComputeUnit.CPU_ONLY)
        if "attention" in components:
            for layer in self.config.attention_layers:
                for capacity in cache_buckets:
                    self.native_models[("attention", layer, capacity)] = open_model(
                        directory / "attention", f"attention_{layer}_{capacity}", compute_units
                    )
        if "moe" in components or "dense" in components:
            layers = range(self.config.n_layers) if "moe" in components else (0,)
            for layer in layers:
                self.native_models[("moe", layer)] = open_model(
                    directory / "moe", f"moe-{layer}",
                    ct.ComputeUnit.CPU_ONLY if layer else compute_units,
                )
        if "projection" in components:
            self.native_models[("projection",)] = open_model(directory / "attention", "projection", compute_units)
        LOGGER.info("Loaded %d Core ML models using %s", len(self.native_models), compute_units.name)

    def _gdn(self, x, layer, state):
        model = self.native_models.get(("gdn", layer))
        if model is None or x.shape[0] != 1 or self._accents is not None:
            return super()._gdn(x, layer, state)
        c = self.config
        recurrent = state.gdn_state.get(layer)
        history = state.conv_state.get(layer)
        result = model.predict({
            "hidden": np.asarray(x, dtype=np.float32),
            "recurrent_state": np.asarray(recurrent, dtype=np.float32) if recurrent is not None else
                np.zeros((c.gdn_heads, c.gdn_head_dim, c.gdn_head_dim), dtype=np.float32),
            "conv_history": np.asarray(history, dtype=np.float32) if history is not None else
                np.zeros((3 * c.gdn_inner, c.gdn_kernel - 1), dtype=np.float32),
        })
        state.gdn_state[layer] = mx.array(result["next_state"])
        state.conv_state[layer] = mx.array(result["next_history"])
        self.native_calls["gdn"] += 1
        return mx.array(result["mixed"])

    def _global_attention(self, x, layer, state, probe, queries):
        position = state.position
        capacity = next((size for size in self.cache_buckets if position < size), None)
        model = self.native_models.get(("attention", layer, capacity))
        if model is None or x.shape[0] != 1 or self._accents is not None or (probe and probe.windows):
            return super()._global_attention(x, layer, state, probe, queries)

        keys, values = state.kv.get(layer, (None, None))
        inputs = cache_inputs(
            self.config,
            position,
            np.asarray(keys[:, :position]) if keys is not None else None,
            np.asarray(values[:, :position]) if values is not None else None,
            capacity,
        )
        inputs["row"] = np.asarray(x, dtype=np.float16)
        result = model.predict(inputs)

        c = self.config
        current_capacity = 0 if keys is None else keys.shape[1]
        if current_capacity <= position:
            size = (((position + 1) + _KV_BLOCK - 1) // _KV_BLOCK) * _KV_BLOCK
            padding = mx.zeros((c.n_kv_heads, size - current_capacity, c.head_dim))
            keys = padding if keys is None else mx.concatenate((keys, padding), axis=1)
            values = mx.zeros_like(padding) if values is None else mx.concatenate((values, padding), axis=1)
        keys[:, position : position + 1] = mx.array(result["key"]).astype(mx.float32)
        values[:, position : position + 1] = mx.array(result["value"]).astype(mx.float32)
        state.kv[layer] = keys, values
        if probe is not None:
            queries[layer] = mx.array(result["query"]).astype(mx.float32)[:, None, :]
        self.native_calls["attention"] += 1
        return mx.array(result["mixed"]).astype(mx.float32)

    def _lin(self, base, x):
        if x.shape[0] == 1 and self._accents is None:
            if base == "output":
                model = self.native_models.get(("projection",))
                if model is not None:
                    result = model.predict({"row": np.asarray(x, dtype=np.float16)})
                    self.native_calls["projection"] += 1
                    return mx.array(result["output"]).astype(mx.float32)
        return super()._lin(base, x)

    def _feed_forward(self, x, layer):
        model = self.native_models.get(("moe", layer))
        if model is None or x.shape[0] != 1 or self._accents is not None:
            return super()._feed_forward(x, layer)
        result = model.predict({"x": np.asarray(x, dtype=np.float16)})
        self.native_calls["moe"] += 1
        return mx.array(result["result"]).astype(mx.float32)


def install(directory, compute_units, components, cache_buckets):
    class LoadedCoreMLBackbone(CoreMLBackbone):
        @classmethod
        def load(cls, path):
            model = super().load(path)
            model.attach(directory, compute_units, components, cache_buckets)
            return model

    # The override is scoped to this launcher process. Existing MLX entry points are untouched.
    engine.Zonos3MLX = LoadedCoreMLBackbone
    if "codec" in components:
        from codec_runtime import CoreMLCodecDecoder

        class LoadedCoreMLCodec(CoreMLCodecDecoder):
            @classmethod
            def load(cls, path):
                return CoreMLCodecDecoder.load(directory / "codec", path, compute_units)

        engine.CodecDecoder = LoadedCoreMLCodec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--components", nargs="+", choices=("gdn", "attention", "dense", "moe", "projection", "codec"), required=True)
    parser.add_argument("--cache-buckets", nargs="+", type=int, choices=CACHE_BUCKETS, default=list(CACHE_BUCKETS))
    parser.add_argument("--compute-units", choices=("CPU_AND_NE", "CPU_ONLY", "ALL"), default="CPU_AND_NE")
    options, upstream_args = parser.parse_known_args()
    if upstream_args and upstream_args[0] == "--":
        upstream_args = upstream_args[1:]
    install(options.models_dir, ct.ComputeUnit[options.compute_units], set(options.components), sorted(set(options.cache_buckets)))
    return serve_upstream(upstream_args)


if __name__ == "__main__":
    raise SystemExit(main())
