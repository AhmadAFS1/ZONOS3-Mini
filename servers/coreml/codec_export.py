"""Export the keep2 neural decoder to seven fixed-shape, streaming ML Programs.

One call accepts one 30 Hz codec frame. The transformer stages operate at their
native rates. Carry every returned history/cache into the next call.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from zonos3_mlx.gguf_io import GGUFFile
from zonos3_mlx.models.codec_decoder import ARCH, read_stages


def weights(file, name):
    return torch.from_numpy(np.array(file.array(name), dtype=np.float32))


def linear(file, name, bias=False):
    weight = weights(file, name + ".weight")
    module = nn.Linear(weight.shape[1], weight.shape[0], bias=bias, device="meta")
    module.weight = nn.Parameter(weight, requires_grad=False)
    if bias:
        module.bias = nn.Parameter(weights(file, name + ".bias"), requires_grad=False)
    return module


def norm(file, name, eps):
    weight = weights(file, name + ".weight")
    module = nn.LayerNorm(weight.shape, eps=eps)
    module.weight = nn.Parameter(weight, requires_grad=False)
    module.bias = nn.Parameter(weights(file, name + ".bias"), requires_grad=False)
    return module


class ConvNext(nn.Module):
    def __init__(self, file, name, eps):
        super().__init__()
        self.register_buffer("kernel", weights(file, name + ".dw.weight")[:, None])
        self.register_buffer("bias", weights(file, name + ".dw.bias"))
        self.norm = norm(file, name + ".norm", eps)
        self.pw1 = linear(file, name + ".pw1", True)
        self.pw2 = linear(file, name + ".pw2", True)
        self.channels, _, self.taps = self.kernel.shape

    def forward(self, x, history):
        window = torch.cat((history, x), dim=0)
        filtered = F.conv1d(window.T.unsqueeze(0), self.kernel, self.bias, groups=self.channels)[0].T
        y = self.pw2(F.gelu(self.pw1(self.norm(filtered))))
        return x + y, window[-(self.taps - 1):]


class Heads(nn.Module):
    def __init__(self, file, name):
        super().__init__()
        self.semantic = name == "sem_head"
        eps = float(file.meta(ARCH + ".convnext_eps"))
        self.blocks = nn.ModuleList(
            ConvNext(file, f"{name}.{n}", eps) for n in range(int(file.meta(f"{ARCH}.{name}.depth")))
        )
        if self.semantic:
            self.proj = linear(file, "sem_head.out", True)
        else:
            self.norm = norm(file, "head.norm", eps)
            self.short = linear(file, "head.out.0", True)
            self.long = linear(file, "head.out.1", True)

    def forward(self, x, history):
        next_history = []
        for idx, block in enumerate(self.blocks):
            x, h = block(x, history[idx])
            next_history.append(h)
        h = torch.stack(next_history, dim=0)
        if self.semantic:
            return self.proj(x), h
        x = self.norm(x)
        return self.short(x), self.long(x), h


class MossLayer(nn.Module):
    def __init__(self, file, prefix, hp, eps, rows):
        super().__init__()
        self.hp = hp
        self.rows = rows
        self.norm1 = norm(file, prefix + ".norm1", eps)
        self.norm2 = norm(file, prefix + ".norm2", eps)
        self.qkv = linear(file, prefix + ".qkv")
        self.wo = linear(file, prefix + ".wo")
        self.ffn1 = linear(file, prefix + ".ffn1")
        self.ffn2 = linear(file, prefix + ".ffn2")
        self.register_buffer("attention_scale", weights(file, prefix + ".attn_scale"))
        self.register_buffer("ffn_scale", weights(file, prefix + ".ffn_scale"))
        self.head_dim = hp.d_model // hp.n_head

    def rotate(self, x, cosine, sine):
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)

    def forward(self, x, kprev, vprev, cosine, sine, mask):
        rows = self.rows
        q, k, v = self.qkv(self.norm1(x)).reshape(rows, 3, self.hp.n_head, self.head_dim).permute(1, 2, 0, 3).unbind(0)
        q = self.rotate(q, cosine, sine)
        k = torch.cat((kprev, self.rotate(k, cosine, sine)), dim=1)
        v = torch.cat((vprev, v), dim=1)
        attention = torch.softmax((q @ k.transpose(-1, -2)) * (self.head_dim ** -0.5) + mask, dim=-1)
        x = x + self.wo((attention @ v).transpose(0, 1).reshape(rows, self.hp.d_model)) * self.attention_scale
        x = x + self.ffn2(F.gelu(self.ffn1(self.norm2(x)))) * self.ffn_scale
        return x, k[:, -(self.hp.context - 1):], v[:, -(self.hp.context - 1):]


class MossStage(nn.Module):
    def __init__(self, file, idx, hp, rows):
        super().__init__()
        self.hp = hp
        self.rows = rows
        name = f"stage.{idx}"
        eps = float(file.meta(ARCH + ".ln_eps"))
        self.in_proj = linear(file, name + ".in")
        self.layers = nn.ModuleList(MossLayer(file, f"{name}.l{n}", hp, eps, rows) for n in range(hp.n_layer))
        self.out_proj = linear(file, name + ".out") if hp.out_dim else nn.Identity()

    def forward(self, x, cache, cosine, sine, mask):
        x = self.in_proj(x)
        next_cache = []
        for idx, layer in enumerate(self.layers):
            x, k, v = layer(x, cache[2 * idx], cache[2 * idx + 1], cosine, sine, mask)
            next_cache.extend((k, v))
        x = self.out_proj(x)
        p = self.hp.patch
        if p > 1:
            x = x.reshape(self.rows, -1, p).transpose(1, 2).reshape(self.rows * p, -1)
        return x, torch.stack(next_cache, dim=0)


def model_definition(file, name, stages):
    if name in ("sem_head", "head"):
        model = Heads(file, name)
        block = model.blocks[0]
        rows = 1 if model.semantic else int(np.prod([hp.patch for hp in stages]))
        shapes = {"x": (rows, block.channels), "history": (len(model.blocks), block.taps - 1, block.channels)}
        outputs = ["latent", "next_history"] if model.semantic else ["short_spec", "long_spec", "next_history"]
    else:
        idx = int(name.removeprefix("stage"))
        hp = stages[idx]
        rows = int(np.prod([s.patch for s in stages[:idx]]))
        model = MossStage(file, idx, hp, rows)
        hd = hp.d_model // hp.n_head
        shapes = {"x": (rows, hp.in_dim), "cache": (2 * hp.n_layer, hp.n_head, hp.context - 1, hd),
                  "cosine": (1, rows, hd // 2), "sine": (1, rows, hd // 2), "mask": (1, rows, hp.context - 1 + rows)}
        outputs = ["latent", "next_cache"]
    return model.eval(), shapes, outputs


def export_model(file, name, stages, folder):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{name}.mlpackage"
    if dest.exists():
        raise FileExistsError(dest)
    model, shapes, outputs = model_definition(file, name, stages)
    example = tuple(torch.zeros(v) for v in shapes.values())
    with torch.inference_mode():
        traced = torch.jit.trace(model, example, check_trace=False)
    package = ct.convert(
        traced, inputs=[ct.TensorType(name=k, shape=v, dtype=np.float32) for k, v in shapes.items()],
        outputs=[ct.TensorType(name=k, dtype=np.float32) for k in outputs],
        minimum_deployment_target=ct.target.iOS18, convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16, skip_model_load=True,
    )
    package.save(str(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="+", help="Export selected packages into an existing matching directory")
    args = parser.parse_args()
    torch.set_num_threads(3)
    file = GGUFFile(args.gguf)
    if file.arch != ARCH or file.meta(ARCH + ".head.variant") != "keep2_plain":
        raise ValueError("Expected a keep2_plain decoder GGUF")
    stages = read_stages(file, ARCH)
    names = ["sem_head", *[f"stage{i}" for i in range(len(stages))], "head"]
    selected = args.only or names
    if not set(selected) <= set(names):
        raise ValueError(f"Unknown stage; choose from {names}")
    with args.gguf.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {"version": 1, "source_sha256": digest, "variant": "keep2_plain", "frames_per_call": 1,
                "packages": names, "stages": [asdict(x) for x in stages]}
    args.out.mkdir(exist_ok=True, parents=True)
    manifest_path = args.out / "codec.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Incompatible existing decoder manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name in selected:
        print(f"Exporting {name}", flush=True)
        export_model(file, name, stages, args.out)


if __name__ == "__main__":
    main()
