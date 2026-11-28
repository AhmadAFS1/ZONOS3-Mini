"""Map only the decoder's host tables, or package those tables for deployment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_gguf(path):
    from gguf import GGUFReader

    gguf = GGUFReader(path)
    meta = lambda name: gguf.get_field("mossdual_istft." + name).contents()
    if gguf.get_field("general.architecture").contents() != "mossdual_istft" or meta("head.variant") != "keep2_plain":
        raise ValueError("Expected mossdual_istft/keep2_plain")
    tensors = {t.name: t.data for t in gguf.tensors}
    names = ["sem.table", "sem.bias", "res.bias", "head.mixer.weight", "resample.kernel",
             *[f"head.window.{i}" for i in range(2)], *[f"res.{i}.table" for i in range(meta("n_codebooks")-1)]]
    residual_biases = [f"res.{i}.bias" for i in range(meta("n_codebooks")-1)]
    if all(name in tensors for name in residual_biases):
        names.extend(residual_biases)
    arrays = {name: tensors[name] for name in names}
    keys = ["sample_rate", "hop", "n_codebooks", "codebook_size", "headroom_db", "head.n_fft", "head.hop",
            "head.max_log_magnitude", "resample.orig", "resample.new", "resample.width"]
    metadata = {key: meta(key) for key in keys}
    for name in ["head", "sem_head"]:
        channels, taps = tensors[name + ".0.dw.weight"].shape
        metadata[name + ".history"] = [int(meta(name + ".depth")), taps - 1, channels]
    return metadata, arrays


def source_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_assets(folder, source):
    expected = json.loads((folder / "codec.json").read_text())["source_sha256"]
    if source is not None:
        if source_hash(source) != expected:
            raise ValueError("The Core ML packages and GGUF have different source hashes")
        return read_gguf(source)
    manifest = json.loads((folder / "host/manifest.json").read_text())
    if manifest["source_sha256"] != expected:
        raise ValueError("The Core ML packages and host tables have different source hashes")
    arrays = {name: np.load(folder / "host" / (name + ".npy"), mmap_mode="r", allow_pickle=False)
              for name in manifest["tables"]}
    return manifest["metadata"], arrays


def export_host(source, folder):
    import tempfile

    expected = json.loads((folder / "codec.json").read_text())["source_sha256"]
    if source_hash(source) != expected:
        raise ValueError("The Core ML packages and GGUF have different source hashes")
    metadata, arrays = read_gguf(source)
    dest = folder / "host"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        staging = Path(temporary) / "host"
        staging.mkdir()
        for name, array in arrays.items():
            np.save(staging / (name + ".npy"), array, allow_pickle=False)
        manifest = {"source_sha256": expected, "metadata": metadata, "tables": sorted(arrays)}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gguf", type=Path)
    cli.add_argument("model_dir", type=Path)
    args = cli.parse_args()
    export_host(args.gguf, args.model_dir)
