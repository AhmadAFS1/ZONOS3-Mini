# ZONOS3-Mini Metal benchmark on iPhone

This isolated benchmark app links the native iOS Metal runtime released by [Corvelis](https://github.com/Corvelis/zonos3-mini-ios). It uses the three unmodified Zyphra GGUFs, accepts the exact corpus shared with the OmniVoice benchmark, and records physical-device TTS timing and WAVs. The app raises the upstream Swift UI’s 160-character limit to fit each complete tutor passage. The native model’s context limit still applies.

Build from the Corvelis checkout at commit `d030c0d7d19e871bf867912c845b1d7a1fd46d2f` with a development provisioning profile for the test device. Supply the existing fixture JSON, including `references[language].wav`, `references[language].sha256`, and each case’s `id`, `language`, `text` and `text_sha256`. Keep the build directory and source recordings outside Git. The script verifies the source recordings and text hashes before signing the app.

```sh
SIGNING_IDENTITY="$DEVELOPMENT_CERTIFICATE" ./build.sh \
  "$CORVELIS_CHECKOUT" "$FIXTURES" "$PROFILE" "$BENCH_BUNDLE_ID" "$BUILD"
```

Install `$BUILD/ZonosBench.app` on the physical phone. Copy the verified GGUF files into its Documents directory with CoreDevice. The app checks the weight hashes at runtime and enrolls the Luna voice separately from each course’s own recording.

```sh
xcrun devicectl device install app --device "$DEVICE" "$BUILD/ZonosBench.app"
xcrun devicectl device copy to --device "$DEVICE" \
  --domain-type appDataContainer --domain-identifier "$BENCH_BUNDLE_ID" \
  --destination Documents \
  --source "$GGUFS/backbone-ptq.gguf" \
  --source "$GGUFS/zac-keep2.gguf" \
  --source "$GGUFS/spk-encoder.gguf"
xcrun devicectl device process launch --device "$DEVICE" \
  --terminate-existing "$BENCH_BUNDLE_ID"
```

One card per course warms the engine before timing. The timed run tests the four fixtures three times and reverses the order on even repeats. Set `DEVICECTL_CHILD_BENCH_ROUNDS` or `DEVICECTL_CHILD_BENCH_CASES` before launch to choose a different repeat count or comma-separated case IDs. The loop uses seed 20261104 and early PCM.

The app writes `Documents/BenchResults/measurements.json`, per-run WAVs and `status.txt`. The benchmark records both first PCM and complete PCM, the arrival time and cumulative sample count of each callback, memory high-water mark and device thermal state. Estimated audible onset adds the first speech-level window’s audio offset to a playback start that would avoid gaps across the observed deliveries. It covers synthesis and the native callback, with model load and course-voice enrollment timed separately. Speaker output and the avatar are outside this harness.

```sh
xcrun devicectl device copy from --device "$DEVICE" \
  --domain-type appDataContainer --domain-identifier "$BENCH_BUNDLE_ID" \
  --source Documents/BenchResults --destination "$RESULTS"
```
