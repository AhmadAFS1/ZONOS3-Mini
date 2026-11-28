# keep2 streaming Core ML decoder

The exporter reads the trained weights of the official `zac-keep2.gguf`. Seven FP16 ML Programs implement the four-block semantic ConvNeXt, five causal MOSS transformer stages, and eight-block ConvNeXt spectral head. A single 30 Hz input frame expands through 1, 2, 4, 8 and 16 stage positions. The adapter carries all ConvNeXt histories and each attention layer’s last context−1 key/value rows between calls. The full context sizes are 150, 300, 480, 480 and 480 stage positions. Each request owns its cache and overlap-add state.

The host reads the original semantic and residual RVQ tables, prepares rotary angles and causal masks, and invokes each Core ML package. The two spectrogram predictions feed the official NumPy overlap-add iSTFT, FIR mixer and 44,160 → 44,100 Hz resampler. A stream yields 1,470 finalized samples from the first frame and finishes with exactly 2,940 samples per input frame. Missing residual codes (`-1`) omit that codebook’s learned row and bias. Gain, delay-pattern alignment, silence prefill and EOS follow the official engine.

## Export and validate

Run from the repository root in an environment containing the project’s MLX dependencies, PyTorch and coremltools 9. These commands use the local official GGUF and the release Spanish reference codes.

```sh
.venv/bin/python servers/coreml/codec_export.py \
  servers/ggml/gguf/zac-keep2.gguf .local-runtime/coreml/codec

.venv/bin/python servers/coreml/codec_compare.py \
  .local-runtime/coreml/codec servers/ggml/gguf/zac-keep2.gguf \
  .local-runtime/voices/Spanish/Ximena_es_F_1.codes.npy \
  .local-runtime/coreml/codec/parity-long --frames 156 --offset 12 --units CPU_AND_NE
```

The seven packages occupy about 273 MiB. The exporter refuses to overwrite a package. To resume an interrupted export, pass the missing names with `--only`, e.g. `--only stage3 stage4 head`. The real GGUF’s SHA-256 binds these packages and the host assets.

The default adapter memory-maps the original GGUF for the host tables only. A deployment can omit that GGUF after packaging the host assets separately. The following command writes about 158 MiB of NumPy tables under `codec/host`. Pass `source=None` to the adapter to use them.

```sh
.venv/bin/python servers/coreml/codec_assets.py \
  servers/ggml/gguf/zac-keep2.gguf .local-runtime/coreml/codec
```

A caller may replace each `NAME.mlpackage` with its matching platform-compiled `NAME.mlmodelc`. The decoder implements `stream()`, incremental `decode(codes)`, `flush()`, whole `decode(codes)`, `decode_rows(...)` and `output_gain(...)`. Standard streaming requests accept any number of code frames. A package inference advances one frame at a time. Core ML framework calls and the fixed-size cache copies contribute to host overhead.

## Measured on M5 Pro

The 156-frame Spanish test emitted 458,640 samples (10.40 s). With CPU and Neural Engine allowed, the complete-code case reached 0.999976 waveform cosine and 41.26 dB signal-to-error ratio versus the original MLX stream; the partial-code case reached 0.999979 and 41.52 dB. Both implementations emitted exactly 1,470, 455,700 and 1,470 samples across first-frame, remainder and flush calls. Every attention stage crossed its cache rollover position. These figures measure agreement with the original decoder for identical codes.

After the packages loaded, Core ML took 0.968 s to decode the complete test sequence and returned its first 1,470 samples in 0.020 s; the original MLX stream took 0.554 s for the same codes in that test. On a separate 8-frame CPU-only comparison the PCM matched the original stream at 36.22 dB with complete codes and 36.16 dB with partial codes. These are codec-only measurements from individual runs. Loading ML Programs, generating speech codes, HTTP transport and playback each have separate timing.

With CPU and Neural Engine allowed, the M5 Pro compute plans for all seven persisted compiled models selected the Neural Engine for all 732 mapped operations and their estimated cost. The CPU still handles framing, table lookup, iSTFT, mixing and resampling. This is compiler placement on the tested Mac. An earlier attempt to specialize the source packages temporarily fell back to CPU when the Apple compiler ran out of scratch space.

[Core ML exporter](codec_export.py) · [Streaming adapter](codec_runtime.py) · [Input and waveform validation](codec_compare.py) · [Official host signal processing](../../model/src/zonos3/codec/stream_host.py)
