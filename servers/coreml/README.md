# ZONOS3-Mini on Core ML

This port uses the official PTQ backbone and keep2 decoder GGUFs. ZONOS3 generates a sequence of audio tokens autoregressively, so this port uses the released checkpoint as-is and has no denoising-step variants.

The public Apple runtimes available at the time of testing were [Zyphra MLX](https://github.com/Zyphra/ZONOS3-Mini/tree/a50e14117d99181ba7f28047b451ba03ba1a09a9/servers/mlx) and a [Swift SDK using ggml and Metal](https://github.com/Corvelis/zonos3-mini-ios/blob/main/docs/README.en.md). The [ONNX exporter](https://github.com/nglmercer/modelsuite-onnx/tree/main/examples/zonos3-mini) demonstrates explicit model state. The Core ML converters here read the installed GGUFs directly.

## Start the tested server

From this checkout, use its Python environment with the upstream MLX dependencies plus PyTorch and Core ML Tools 9. The installed packages are in `.local-runtime/coreml`. Run this command and open [Voice Studio](http://127.0.0.1:19494/studio).

```sh
servers/coreml/serve.sh
```

The server passes generation through the existing tokenizer, conditioning, sampler and HTTP streaming pipeline. The default switches the first dense feed-forward layer during single-row decoding and all seven neural stages of the keep2 codec to Core ML with `CPU_AND_NE`. It uses the official overlap-add inverse STFT, mix and resampling on the host. MLX runs the rest of the backbone and its prompt prefill. Each request owns its own recurrent and decoder state.

| Component | Export status | M5 Pro Core ML placement |
|---|---|---|
| keep2 codec neural stages | Seven packages, validated on actual Luna codes through complete-frame and early-partial streaming | Neural Engine preferred for all 732 mapped ops across seven models |
| First dense feed-forward layer | Validated against the original MLX layer | Neural Engine preferred for all 6 mapped ops |
| Ten sparse expert layers | All packages exported using the release Q4_0 constants and original top-two routing | CPU preferred in the layer 1 test |
| Two global attention layers and audio-code output projection | Single-row exports covering fixed KV capacities 128, 512 and 2048, plus output projection | CPU preferred in the tested attention and projection packages |
| Gated DeltaNet recurrence | All nine CPU-only packages passed state and output parity over 24 real prompt rows each | Fused Neural Engine execution changed the recurrent state and failed the same parity check |

The Apple compute plan reports preferred device placement and estimated cost. The benchmark is from a physical M5 Pro running macOS. The iPhone 12 Pro and MuseTalk remain to be measured. [Apple compute-plan documentation](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)

## Matched streaming test

Warm medians from three interleaved local runs, with the existing Spanish and Urdu Luna preset for each language. Time to audible speech is estimated from received PCM chunks and leading silence. Total time measures receipt of the last PCM chunk and includes speech generation and decoding. Native configuration is Core ML dense layer 0 and keep2 codec, with MLX for the rest.

| Reply | MLX first audible / complete | Core ML first audible / complete |
|---|---:|---:|
| Spanish card | 0.66 / 0.19 s | 0.66 / 0.27 s |
| Long Spanish lesson | 0.36 / 1.94 s | 0.37 / 3.65 s |
| Long Urdu lesson | 0.33 / 1.68 s | 0.34 / 3.26 s |

The first audible estimate for the card includes its leading silence. Playback can therefore start after generation has already finished. The native streaming path produced 25.20 seconds of Spanish audio and 22.47 seconds of Urdu audio. The working configuration demonstrates Neural Engine placement for the decoder. MLX still completes long replies sooner on this Mac.

On a separate 156-frame test of identical real Spanish audio tokens, the Core ML decoder produced exactly 458,640 PCM samples (10.40 s). It decoded in 0.97 s with a cosine of 0.99998 and 41.26 dB SNR against MLX. The early-partial path achieved 0.99998 cosine and 41.52 dB SNR. [Codec reproduction and streaming details](codec.md)

A local transcription recovered the short card on both paths. It also reported an extra syllable near the second Spanish phrase in both long versions, with different transcripts for the two engines. These audio samples validate the streaming path. Pronunciation equivalence remains to be measured.

Local receipts and WAVs are in `../../.local-runtime/coreml/ane-timing`. The compiled-model placement summaries are in `../../.local-runtime/coreml/codec`. The feed-forward probes are in `../../work/coreml-moe`.

## Rebuild

Start at the repo root. These commands reuse the existing downloaded checkpoint.

```sh
.venv/bin/python servers/coreml/moe_probe.py \
  --gguf servers/ggml/gguf/backbone-ptq.gguf \
  --export-all .local-runtime/coreml/moe

.venv/bin/python servers/coreml/attention.py \
  servers/ggml/gguf/backbone-ptq.gguf .local-runtime/coreml/attention --logit-head
```

Follow the [codec export instructions](codec.md) to build the deployed decoder and the [recurrent export instructions](gdn.md) to reproduce the CPU parity check. The experimental server accepts `--components gdn moe attention projection codec`. It requires more temporary storage at startup than the tested launcher. The experiment reached the low-space threshold while loading the full set of packages, so end-to-end timing is available for the default configuration only. The feed-forward and attention output projection use the Core ML iOS 18 blockwise quantization format. The profile-specific global attention exports use static shapes and an explicit KV cache. The engine selects the smallest supplied capacity at each row. It uses the original sequence path for prefill, accent adapters and attention probes with custom windows.

On macOS, `compile_packages.py` can place compiled bundles next to their source packages. It compares the compiled weights to the package weights and clones identical files on APFS. Use `--scratch` on a volume with compiler space. Core ML and the Neural Engine compiler may also allocate system temporary files at model load.

```sh
.venv/bin/python servers/coreml/compile_packages.py \
  .local-runtime/coreml/moe/moe-0.mlpackage \
  .local-runtime/coreml/codec/{head,sem_head,stage0,stage1,stage2,stage3,stage4}.mlpackage
```

To profile another component, use `placement.py` with a compiled model. To compare the streaming servers, pass a fixture JSON with the prior Mac benchmark shape to `compare_http.py`. It expects a saved speaker named `Luna <language>` on each server. Use the MLX server on port 19493 and this backend on 19494.
