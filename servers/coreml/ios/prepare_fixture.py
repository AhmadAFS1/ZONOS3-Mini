"""Create compact real-code inputs and Mac golden spectra for the Swift keep2 bench."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import coremltools as ct
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codec_runtime import CoreMLCodecDecoder


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_fixture(model_dir, gguf, codes_path, out, offset, frames):
    ids = np.load(codes_path, allow_pickle=False)[offset : offset + frames]
    if ids.ndim != 2 or len(ids) != frames or np.min(ids) < 0:
        raise ValueError("Expected complete speech codes for all requested frames")
    decoder = CoreMLCodecDecoder.load(model_dir, gguf, ct.ComputeUnit.CPU_AND_NE)
    if ids.shape[1] != decoder.n_codebooks or np.max(ids) >= decoder.codebook_size:
        raise ValueError("Codes do not match the exported codec vocabulary")
    out.mkdir(parents=True, exist_ok=True)
    stream = decoder.stream()
    selected_frames = sorted({0, frames // 2, frames - 1})
    inputs = []
    spectra = []
    t = decoder.tables
    for frame, row in enumerate(ids):
        semantic = (t["sem.table"][row[0]] + t["sem.bias"])[None]
        residual = [t[f"res.{i}.table"][token] for i, token in enumerate(row[1:])]
        residual.append(t["res.bias"])
        # Store projections as separate rows to preserve the original accumulation order.
        inputs.extend([semantic.ravel(), *residual])
        prediction = decoder.models["sem_head"].predict({"x": semantic, "history": stream.semantic_history})
        stream.semantic_history = prediction["next_history"]
        latent = prediction["latent"]
        for vector in residual:
            latent = latent + vector
        for index, stage in enumerate(stream.stages):
            latent = stage.evaluate(decoder.models[f"stage{index}"], latent, frame)
        prediction = decoder.models["head"].predict({"x": latent, "history": stream.head_history})
        stream.head_history = prediction["next_history"]
        if frame in selected_frames:
            spectra.extend(prediction[name].ravel() for name in ("short_spec", "long_spec"))

    np.concatenate(inputs).astype("<f4").tofile(out / "inputs.f32")
    np.concatenate(spectra).astype("<f4").tofile(out / "golden.f32")
    spec = json.loads((model_dir / "codec.json").read_text())
    spec.update(
        frames=frames,
        semantic_width=int(semantic.size),
        residual_width=int(residual[0].size),
        residual_tables=len(residual),
        spectrum_counts=[int(prediction[key].size) for key in ("short_spec", "long_spec")],
        selected_frames=selected_frames,
        source_codes_sha256=digest(codes_path),
        source_offset=offset,
        golden_compute_units="CPU_AND_NE",
    )
    (out / "fixture.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("codes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offset", type=int, default=12)
    parser.add_argument("--frames", type=int, default=156)
    args = parser.parse_args()
    if args.offset < 0 or args.frames < 2:
        parser.error("Offset must be nonnegative and frames must be at least two")
    prepare_fixture(args.model_dir, args.gguf, args.codes, args.out, args.offset, args.frames)
