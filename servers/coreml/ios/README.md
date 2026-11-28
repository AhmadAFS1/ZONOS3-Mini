# Native iPhone keep2 neural codec benchmark

This Swift harness runs all seven Core ML keep2 neural packages against 156 real codec frames from the official Spanish Ximena sample. It carries every convolution history and attention cache across the stream, including past cache rollover. The fixture carries the codebook rows and Mac reference spectra at the first, middle and last frame. The report measures model load, first spectrum and the sum of per-frame execution times across each warm trial. It also records spectral cosine, RMSE, peak absolute error and thermal state. With `--placement`, the app asks Core ML to report the preferred device for every operation in each of the seven programs.

The harness ends at the two spectral heads. It benchmarks the neural stack and its Swift cache handoff. Codebook lookup, inverse STFT, final PCM, voice decoding and playback are outside the measurement. These timings cannot substitute for a phone text-to-audio comparison. The iPhone models use the Core ML iOS 18 export format.

## Prepare and build

From the repository root, generate the fixture next to the iOS-compiled packages. The command uses the existing GGUF and checked Core ML export. The output is roughly 280 MiB including the compiled weights.

```sh
mkdir -p "$bench_assets"
.venv/bin/python servers/coreml/ios/prepare_fixture.py \
  .local-runtime/coreml/codec servers/ggml/gguf/zac-keep2.gguf \
  .local-runtime/voices/Spanish/Ximena_es_F_1.codes.npy "$bench_assets"

for name in sem_head stage0 stage1 stage2 stage3 stage4 head; do
  xcrun coremlcompiler compile ".local-runtime/coreml/codec/$name.mlpackage" \
    "$bench_assets" --platform ios --deployment-target 18.0
done

ZONOS_SIGNING_IDENTITY="$development_signing_identity" \
  servers/coreml/ios/build.sh "$bench_build" "$development_provisioning_profile"
```

The default app ID is `com.zonos3.codecbench`. To match a specific development provisioning profile, set `ZONOS_BENCH_BUNDLE_ID` when building. Install the signed `Zonos3CodecBench.app` through Xcode Devices and Simulators or `xcrun devicectl device install app`. Copy the fixture and the seven compiled folders under the app's `Documents/CodecBench` directory using the development device file service. Each model directory sits beside `fixture.json`, `inputs.f32` and `golden.f32`.

Launch the app in the foreground on a physical iPhone. Default compute units are `cpu-and-ne` and the default is three warm trials. Use `--units cpu-only` for a CPU control. Pass `--placement` to collect a hardware placement report after timing. The finished JSON appears in the app and in `Documents/CodecBench/codec-swift-<units>.json`. For repeat measurements, run the device cool and leave an interval for the reported thermal state to return to nominal.

The same Swift source builds a macOS CLI with `xcrun swiftc -parse-as-library -O`. Pass `--assets` for the fixture path and `--models` for the directory containing the locally compiled packages. Use this smoke command with target-specific packages from the Mac's original export.

[Keep2 model and host DSP notes](../codec.md)
