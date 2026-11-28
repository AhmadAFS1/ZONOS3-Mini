"""Core ML streaming keep2 decoder. Each request owns its own causal state."""
import json
from pathlib import Path

import coremltools as ct
import numpy as np
from zonos3.codec.stream_host import IstftHeadStream, ResamplerStream
from zonos3.tts.stream import StreamDecoder

if __package__:
    from .codec_assets import load_assets
else:
    from codec_assets import load_assets

EMPTY = np.empty(0, dtype=np.float32)


def load_model(folder, name, units):
    compiled = folder / f"{name}.mlmodelc"
    if compiled.is_dir():
        return ct.models.CompiledMLModel(str(compiled), compute_units=units)
    package = folder / f"{name}.mlpackage"
    if not package.is_dir():
        raise FileNotFoundError(package)
    return ct.models.MLModel(str(package), compute_units=units)


class CoreMLCodecDecoder:
    def __init__(self, folder, source=None, compute_units=ct.ComputeUnit.ALL):
        folder = Path(folder)
        spec = json.loads((folder / "codec.json").read_text())
        if spec["version"] != 1 or spec["frames_per_call"] != 1 or spec["variant"] != "keep2_plain":
            raise ValueError("Unsupported keep2 Core ML package")
        self.meta, self.tables = load_assets(folder, source)
        self.stages = spec["stages"]
        self.id = spec["variant"]
        self.name = Path(source).name if source is not None else "zac-keep2.gguf"
        self.path = str(folder)
        self.n_codebooks = int(self.meta["n_codebooks"])
        self.codebook_size = int(self.meta["codebook_size"])
        self.sample_rate = int(self.meta["sample_rate"])
        self.hop = int(self.meta["hop"])
        self.headroom_db = float(self.meta["headroom_db"])
        self.early_decode = all(f"res.{i}.bias" in self.tables for i in range(self.n_codebooks-1))
        required = ["sem_head", *[f"stage{i}" for i in range(len(self.stages))], "head"]
        if required != spec["packages"]:
            raise ValueError("Incomplete codec package manifest")
        self.models = {name: load_model(folder, name, compute_units) for name in required}

    @classmethod
    def load(cls, folder, source=None, compute_units=ct.ComputeUnit.ALL):
        return cls(folder, source, compute_units)

    def output_gain(self, headroom_db=None):
        return 10.0 ** (-(self.headroom_db if headroom_db is None else headroom_db) / 20)

    def stream(self):
        return CoreMLCodecStream(self)

    def decode(self, codes):
        ids = np.asarray(codes)
        if ids.ndim != 2 or ids.shape[1] != self.n_codebooks:
            raise ValueError(f"Expected [frames,{self.n_codebooks}] codes, got {ids.shape}")
        if len(ids) == 0:
            return EMPTY.copy()
        session = self.stream()
        complete_ids = np.clip(ids, 0, self.codebook_size - 1).astype(np.int32)
        return np.concatenate([session.decode(complete_ids), session.flush()])

    def decode_rows(self, rows, *, prefill, eos_frame, context_codes=None, audio_pad_id=4097, overlap=4):
        def decode(codes):
            if ((codes < 0) | (codes >= self.codebook_size)).any():
                raise ValueError("decode rows hold non-codec tokens")
            return self.decode(codes)
        scheduler = StreamDecoder(decode, n_codebooks=self.n_codebooks, audio_pad_id=audio_pad_id,
                                  hop=self.hop, prefill_rows=prefill, context_codes=context_codes,
                                  mode="whole", overlap_frames=overlap)
        for row in rows:
            scheduler.push(row, eos_frame)
        return scheduler.finish()


class StageState:
    def __init__(self, hp, rows):
        self.cache = np.zeros((2 * hp["n_layer"], hp["n_head"], hp["context"] - 1,
                               hp["d_model"] // hp["n_head"]), dtype=np.float32)
        self.rows = rows
        self.context = hp["context"]
        dims = self.cache.shape[-1]
        self.freq = np.exp(-np.log(10000.0) * np.arange(0, dims, 2, dtype=np.float32) / dims)
        self.rel = np.arange(rows, dtype=np.int32)
        self.keys = np.arange(1 - self.context, rows, dtype=np.int32)
        diff = self.rel[:, None] - self.keys
        self.causal = (diff >= 0) & (diff < self.context)

    def evaluate(self, model, latent, frame):
        pos = frame * self.rows
        theta = ((pos + self.rel).astype(np.float32)[:, None] * self.freq)[None]
        visible = self.causal & (pos + self.keys >= 0)
        mask = np.where(visible, np.float32(0), np.float32(-1e4))[None]
        values = model.predict({"x": latent, "cache": self.cache, "cosine": np.cos(theta),
                                "sine": np.sin(theta), "mask": mask})
        self.cache = values["next_cache"]
        return values["latent"]


class CoreMLCodecStream:
    def __init__(self, decoder):
        self.decoder = decoder
        self.frames = 0
        self.finished = False
        meta, tables = decoder.meta, decoder.tables
        self.semantic_history = np.zeros(meta["sem_head.history"], dtype=np.float32)
        self.head_history = np.zeros(meta["head.history"], dtype=np.float32)
        rows = 1
        self.stages = []
        for hp in decoder.stages:
            self.stages.append(StageState(hp, rows))
            rows *= hp["patch"]
        self.head = IstftHeadStream(meta["head.n_fft"], meta["head.hop"],
                                    [tables["head.window.0"], tables["head.window.1"]],
                                    tables["head.mixer.weight"], meta["head.max_log_magnitude"])
        self.resampler = ResamplerStream(tables["resample.kernel"], meta["resample.orig"],
                                         meta["resample.new"], meta["resample.width"])

    def decode(self, codes):
        if self.finished:
            raise RuntimeError("decode after flush")
        ids = np.asarray(codes)
        d = self.decoder
        if ids.ndim != 2 or ids.shape[1] != d.n_codebooks:
            raise ValueError(f"Expected [frames,{d.n_codebooks}] codes, got {ids.shape}")
        if ids.dtype.kind not in "iu" or (ids < -1).any() or (ids >= d.codebook_size).any() or (ids[:, 0] < 0).any():
            raise ValueError("Expected valid codec IDs, or -1 for an omitted residual code")
        if not d.early_decode and (ids[:, 1:] < 0).any():
            raise ValueError("Partial decode requires per-codebook residual biases")
        if len(ids) == 0:
            return EMPTY.copy()
        return np.concatenate([self._frame(row) for row in ids])

    def _frame(self, row):
        d = self.decoder
        tables = d.tables
        sem = (tables["sem.table"][row[0]] + tables["sem.bias"])[None]
        out = d.models["sem_head"].predict({"x": sem, "history": self.semantic_history})
        self.semantic_history = out["next_history"]
        latent = out["latent"]
        for i, token in enumerate(row[1:]):
            if token >= 0:
                latent = latent + tables[f"res.{i}.table"][token]
        latent = latent + tables["res.bias"]
        for i in np.flatnonzero(row[1:] < 0):
            latent = latent - tables[f"res.{i}.bias"]
        for i, stage in enumerate(self.stages):
            latent = stage.evaluate(d.models[f"stage{i}"], latent, self.frames)
        out = d.models["head"].predict({"x": latent, "history": self.head_history})
        self.head_history = out["next_history"]
        self.frames += 1
        return self.resampler.push(self.head.push(out["short_spec"], out["long_spec"]))

    def flush(self):
        if self.finished or not self.frames:
            self.finished = True
            return EMPTY.copy()
        self.finished = True
        return np.concatenate([self.resampler.push(self.head.flush()), self.resampler.flush()])
