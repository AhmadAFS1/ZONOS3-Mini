# iPhone 12 Pro voice comparison

Compare warm ZONOS3-Mini and 12-step OmniVoice on the same physical iPhone 12 Pro. Use the paired Lingua Spanish and Urdu tutor replies and the matching Spanish or Urdu Luna reference for each lesson. Each reply has English explanations and target-language material. Include a short pronunciation card where each engine supports it.

For each run, measure from submission of the final text to the first playable PCM and to complete PCM. Record generated duration, any audio underruns, active memory and completion or device errors. Keep the codec output and request settings with the timing. When a configuration streams, estimate uninterrupted audible start from PCM delivery and the first non-silent window. Use the same metric definitions across backends and report any instrumentation gaps. Compare tutor with MuseTalk active as a separate run once both synthesis configurations work on the device.

The ZONOS3-Mini Metal path provides a baseline from the same release checkpoint. The Core ML comparison targets the keep2 neural decoder on the device while preserving causal state and the release’s audio processing. The Mac profile showed Core ML placement and parity for the decoder and CPU-only parity for the Gated DeltaNet mixers. Verify placement and output on the physical iPhone before attributing any performance difference to the Neural Engine. Use one model concurrently per test and warm it before timed trials.

[Mac implementation and baseline](README.md) · [keep2 export and state layout](codec.md) · [Gated DeltaNet parity](gdn.md)
