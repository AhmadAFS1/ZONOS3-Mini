# iPhone 12 Pro voice comparison

Compare warm ZONOS3-Mini and 12-step OmniVoice on the same physical iPhone 12 Pro. Use the paired Lingua Spanish and Urdu tutor replies and the matching Spanish or Urdu Luna reference for each lesson. Each reply has English explanations and target-language material. Include a short pronunciation card where each engine supports it.

For each run, measure from submission of the final text to the first playable PCM and to complete PCM. Record generated duration, any audio underruns, active memory and completion or device errors. Keep the codec output and request settings with the timing. When a configuration streams, estimate uninterrupted audible start from PCM delivery and the first non-silent window. Use the same metric definitions across backends and report any instrumentation gaps. Compare tutor with MuseTalk active as a separate run once both synthesis configurations work on the device.

The ZONOS3-Mini Metal path provides a baseline from the same release checkpoint. The Core ML comparison targets the keep2 neural decoder on the device while preserving causal state and the release’s audio processing. The Mac profile showed Core ML placement and parity for the decoder and CPU-only parity for the Gated DeltaNet mixers. Verify placement and output on the physical iPhone before attributing any performance difference to the Neural Engine. Use one model concurrently per test and warm it before timed trials.

[Mac implementation and baseline](README.md) · [keep2 export and state layout](codec.md) · [Gated DeltaNet parity](gdn.md)

## Physical-device results

Each engine ran three warm trials per lesson on an iPhone 12 Pro with iOS 26.2. OmniVoice ran Core ML at 12 steps for long replies and 16 for cards. ZONOS3 used the official PTQ checkpoint through ggml Metal. The paired test reused the same strings and course-language reference recordings. It ran each engine in its own standalone app.

| Fixture | Estimated audible start, ZONOS3 / OmniVoice | Complete audio, ZONOS3 / OmniVoice |
|---|---:|---:|
| Long Spanish lesson | 0.41 / 1.61 s | 7.96 / 8.26 s |
| Long Urdu lesson | 0.59 / 1.93 s | 6.98 / 6.17 s |
| Spanish pronunciation card | 0.82 / 1.91 s | 0.86 / 1.15 s |
| Urdu pronunciation card | 0.52 / 1.82 s | 1.37 / 1.18 s |

Estimated audible start uses the delivered audio and actual chunk or piece availability. ZONOS3 delivered streamed PCM. OmniVoice's benchmark waited for the full waveform before playback, so its piece timing models streaming and its actual player advanced after 8.37 seconds for Spanish and 6.28 for Urdu. OmniVoice reached fair thermal state during the run. The small difference in Spanish completion time needs a thermally matched retest.

Both offline recognizers recovered the correct Urdu card from OmniVoice. Both detected added words after the requested term in ZONOS3's Urdu card. The test supports keeping OmniVoice and trying ZONOS3 for Spanish streaming. A live MuseTalk call remains to be timed.

The [native Swift codec benchmark](ios/README.md) separately processed the same 156 frames on the iPhone in two Core ML modes. The frames represent 10.4 seconds of audio. Across three repeats at fair thermal state, CPU-only finished neural decode in 2.59 seconds versus 4.01 seconds with CPU and Neural Engine allowed. The latter configuration's compute plan preferred the Neural Engine for 688 of 732 operations. Both modes matched the Mac spectra at cosine above 0.99997 over the sampled frames. These measurements cover the neural decoder through spectrogram output.
