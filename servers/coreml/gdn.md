# ZONOS3 Core ML gated delta network

The installed PTQ backbone contains nine gated delta network (GDN) layers. Each exported mixer reads the layer's own checkpoint weights and advances one row. The mixer takes a `hidden` tensor of shape `[1, 1024]`, `recurrent_state` of shape `[4, 128, 128]` and `conv_history` of shape `[1536, 3]`. It returns `mixed`, `next_state` and `next_history`, with the same shapes. Each request starts with zero-valued state and history. The feature interface uses FP32 and the default ML Program uses FP16 for computation.

`block-0.mlpackage` also incorporates the embedding normalization, two-source attention residual and first dense feed-forward network. Its input name `embedding` replaces `hidden`. It returns `attention`, `feed_forward`, `next_state` and `next_history`.

## Verified on the M5 Pro

All nine mixers and the first complete block passed CPU-only parity over 24 consecutive prompt rows from the Spanish lesson using the Spanish Luna embedding. Every step consumes the prior step's actual Core ML outputs for recurrence and history. The expected values come from Zyphra's official MLX GDN with the same checkpoint and layer inputs. Worst relative L2 error was **1.96%** across the nine mixers and **1.61%** for block zero. The Apple Neural Engine run failed the same sustained-state check. Its compute plan preferred the Neural Engine even though the recurrent state diverged. In a separate check every small standalone projection selected the CPU when the Neural Engine was allowed. The CPU-only GDN packages are the qualified variants.

The compiled models used for checking are temporary. To reproduce, from the ZONOS3 checkout use:

```sh
.venv/bin/python servers/coreml/export_gdn.py \
  --backbone servers/ggml/gguf/backbone-ptq.gguf \
  --fixtures "$ZONOS_BENCH_FIXTURES" \
  --embedding .local-runtime/voices/Luna_es.embedding.npy \
  --output .local-runtime/coreml/gdn \
  --block-zero --layers all --rows 24 --evaluate CPU_ONLY --compute-plan
```

Each package has a peer JSON receipt with error, timing and compute placement. `block-0-ane-diagnostics.json` and `gdn-0-ane-diagnostics.json` preserve the failed Neural Engine variants, which expose extra diagnostic outputs. `projection-placement.json` records the separate projection checks. A direct square root and division, with an algebraically cancelling normalization scale, avoids the reciprocal-square-root fusion failure seen in the CPU backend.
