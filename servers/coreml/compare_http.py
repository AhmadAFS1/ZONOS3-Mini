"""Time the same warmed ZONOS3 streaming request on two local backends."""

import argparse
import hashlib
import json
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import requests

SAMPLE_RATE = 44_100
SEED = 20261104


def measure(session, base, case, seed, voice_id):
    started = time.perf_counter()
    arrivals = []
    pcm = bytearray()
    payload = {
        "text": case["text"], "language": case["language"], "stream": True, "seed": seed,
        "speaker_mode": "embedding", "speaker_embedding_id": voice_id,
    }
    with session.post(base + "/v2/generate", json=payload, stream=True, timeout=(8, 480)) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=None):
            pcm.extend(chunk)
            arrivals.append((time.perf_counter() - started, len(pcm) // 4))
    finished = time.perf_counter() - started
    if not arrivals or not pcm or len(pcm) % 4:
        raise RuntimeError("Stream did not return complete PCM samples")
    samples = np.frombuffer(pcm, dtype="<f4")
    if not np.isfinite(samples).all() or not np.any(np.abs(samples) > 0.02):
        raise RuntimeError("Stream did not contain finite speech-level audio")
    window = SAMPLE_RATE // 50
    complete = samples[: len(samples) // window * window].reshape(-1, window)
    loud = np.flatnonzero(np.mean(complete**2, axis=1) > 10**(-45/10))
    previous = [0] + [count for _, count in arrivals[:-1]]
    start_without_gaps = max(at - count / SAMPLE_RATE for (at, _), count in zip(arrivals, previous))
    return {
        "first_pcm_s": arrivals[0][0],
        "estimated_audible_s": start_without_gaps + int(loud[0]) * window / SAMPLE_RATE,
        "complete_s": finished,
        "audio_s": len(samples) / SAMPLE_RATE,
        "chunks": arrivals,
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
    }, samples


def wav_file(path, samples):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--case", nargs="+", default=["es-card", "ur-card"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--mlx", default="http://127.0.0.1:19493")
    parser.add_argument("--native", default="http://127.0.0.1:19494")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    cases = {case["id"]: case for case in json.loads(args.fixtures.read_text())["cases"]}
    urls = {"mlx": args.mlx, "coreml": args.native}
    session = requests.Session()
    session.trust_env = False
    records = []
    voices = {}
    for backend, base in urls.items():
        response = session.get(base + "/v2/speakers", timeout=10)
        response.raise_for_status()
        voices[backend] = {voice["label"]: voice["id"] for voice in response.json()["speakers"]}
        warm = cases[args.case[0]]
        measure(session, base, warm, SEED, voices[backend]["Luna " + warm["language"]])

    for round_number in range(args.rounds):
        backends = list(urls) if round_number % 2 == 0 else list(reversed(urls))
        for key in args.case:
            case = cases[key]
            for backend in backends:
                row, samples = measure(session, urls[backend], case, SEED, voices[backend]["Luna " + case["language"]])
                row.update(case=key, backend=backend, round=round_number)
                records.append(row)
                if round_number == 0:
                    wav_file(args.destination / f"{backend}-{key}.wav", samples)
                (args.destination / "trials.json").write_text(json.dumps(records, indent=2) + "\n")
                print(backend, key, round_number, *(round(row[k], 3) for k in
                      ("first_pcm_s", "estimated_audible_s", "complete_s", "audio_s")), flush=True)

    summary = {}
    for key in args.case:
        summary[key] = {}
        for backend in urls:
            rows = [row for row in records if row["case"] == key and row["backend"] == backend]
            summary[key][backend] = {
                metric: statistics.median(row[metric] for row in rows)
                for metric in ("first_pcm_s", "estimated_audible_s", "complete_s", "audio_s")
            }
    (args.destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
