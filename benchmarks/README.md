# Benchmarks

Run from the repo root, so `benchmarks` resolves as a package:

```bash
python3 -m benchmarks.tune_grouped_gemm_mxfp8 --model qwen3
```

| File | Purpose |
| ---- | ------- |
| `bench_grouped_gemm.py` | Forward and training-step timing per MoE shape: flydsl bf16 and MXFP8 vs TransformerEngine CK (`grouped_dense`, bf16) vs XLA `ragged_dot` (fp16). TE is optional |
| `bench_utils.py` | Timing (`bench_one`, L2 flush) and TFLOP/s, GB/s helpers |
| `model_shapes.py` | MoE `(K, G, N)` shapes per model: Qwen3-30B, Mixtral-8x7B, DeepSeek-V3 |
| `bench_flash_attn.py` | Causal flash attention, forward and a training step, vs plain XLA attention, for GQA and DeepSeek MLA shapes |
| `tune_grouped_gemm_mxfp8.py` | Sweeps MXFP8 grouped NT configs and merges the winners into `jax_flydsl/kernels/grouped_gemm/grouped_gemm_mxfp8_tuned.json`. Retune when the hardware or ROCm version changes |
| `tune_grouped_gemm_mxfp8_wgrad.py` | The same for the MXFP8 wgrad kernel, into `jax_flydsl/kernels/grouped_gemm/grouped_gemm_mxfp8_wgrad_tuned.json` (not shipped: the default won on the shapes tried) |

The scripts print their own tables; the `bench_*` ones take `--json PATH` to save the rows, the tuners `--output PATH`. Results depend on the
hardware, ROCm and library versions, so run them on your own machine.
