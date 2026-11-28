"""Compare a real keep2 export with the official incremental MLX decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import wave

import coremltools as ct
import numpy as np
from zonos3_mlx.models.codec_decoder import CodecDecoder

if __package__:
    from .codec_runtime import CoreMLCodecDecoder
else:
    from codec_runtime import CoreMLCodecDecoder


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        writer.writeframes(np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2").tobytes())


def compare(reference, result):
    if reference.shape != result.shape or not np.isfinite(result).all():
        raise AssertionError("Wrong sample count or nonfinite decoder output")
    x, y = reference.astype(np.float64), result.astype(np.float64)
    error = y - x
    return {"samples": len(x), "cosine": float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))),
            "snr_db": float(10 * np.log10(np.sum(x*x) / max(np.sum(error*error), 1e-35))),
            "rmse": float(np.sqrt(np.mean(error*error))), "peak_abs_error": float(np.max(np.abs(error)))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_dir", type=Path)
    cli.add_argument("gguf", type=Path)
    cli.add_argument("codes", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--frames", type=int, default=12)
    cli.add_argument("--offset", type=int, default=12)
    cli.add_argument("--units", choices=[x.name for x in ct.ComputeUnit], default="CPU_ONLY")
    args = cli.parse_args()
    ids = np.load(args.codes, allow_pickle=False)[args.offset:args.offset + args.frames]
    if len(ids) != args.frames or args.frames < 2:
        raise ValueError("Need at least two valid frames inside the source codes")
    args.out.mkdir(exist_ok=True, parents=True)
    result = {"source_codes_sha256": hashlib.sha256(args.codes.read_bytes()).hexdigest(), "source_codes": str(args.codes),
              "source_offset": args.offset, "frames": args.frames, "units": args.units, "cases": []}
    reference = CodecDecoder.load(args.gguf)
    start = time.perf_counter()
    candidate = CoreMLCodecDecoder.load(args.model_dir, args.gguf, getattr(ct.ComputeUnit, args.units))
    result["coreml_load_s"] = time.perf_counter() - start
    inputs = [("complete", ids)]
    if candidate.early_decode and reference.early_decode:
        partial = ids.copy()
        partial[0, 5:] = -1
        partial[-2, 3:5] = -1
        inputs.append(("early-partial", partial))
    for label, codes in inputs:
        streams = [reference.stream(), candidate.stream()]
        first_times, full_times, output = [], [], []
        for stream in streams:
            start = time.perf_counter()
            first = stream.decode(codes[:1])
            first_times.append(time.perf_counter()-start)
            pieces = [first, stream.decode(codes[1:]), stream.flush()]
            full_times.append(time.perf_counter()-start)
            output.append(pieces)
        a, b = output
        assert [len(chunk) for chunk in a] == [len(chunk) for chunk in b]
        joined = [np.concatenate(x) for x in output]
        assert len(joined[0]) == len(codes) * reference.hop
        stats = compare(*joined)
        stats.update(case=label, emitted_samples=[len(x) for x in b], reference_first_s=first_times[0], reference_full_s=full_times[0],
                     coreml_first_s=first_times[1], coreml_full_s=full_times[1])
        result["cases"].append(stats)
        for impl, pcm in zip(["reference", "coreml"], joined):
            write_wav(args.out / f"{label}-{impl}.wav", pcm)
        print(stats, flush=True)
        (args.out / "codec-parity.json").write_text(json.dumps(result, indent=2) + "\n")
        if stats["cosine"] < .995 or stats["snr_db"] < 20:
            raise AssertionError("Codec parity below cosine 0.995 or signal-to-error 20 dB")


if __name__ == "__main__":
    main()
