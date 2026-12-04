# Contributing

## Setup and tests

Set up as in the [README](README.md#install), then:

```bash
pytest tests/ -v                 # the operator tests need a gfx950 GPU
pytest tests/bridge -v           # the bridge contract, on tiny kernels
```

Tests skip cleanly when the FlyDSL wheel is absent, and the multi-GPU ones skip below 2 GPUs. Please run the
suite against both ends of the supported range when you touch the bridge: the FlyDSL floor and the newest
allowed (`pyproject.toml`), on the JAX versions the README lists.

## What a change needs

- **A test.** A reference comparison, a gradient check against `jax.vjp` with a non-uniform cotangent, and
  `jit`; [`PORTING.md`](PORTING.md#6-test-checklist) has the checklist.
  Do not assert on memory a kernel never writes: it holds whatever was there before and makes the test flaky.
- **Docs that run.** The operator examples in `jax_flydsl/ops/README.md` are slices of
  `examples/operator_usage.py`, which the tests execute; keep them in sync. Run any other code block you change.
- **A benchmark, if you claim speed**, against what XLA does without your kernel (`benchmarks/`).

## Adding or porting a kernel

[`PORTING.md`](PORTING.md) is the guide. In short: the FlyDSL kernel goes in `jax_flydsl/kernels/<op>.py` and
never imports JAX; the JAX op goes in `jax_flydsl/ops/<op>.py`; names follow `<op>_<dtype>[_<variant>]`, the
same in both; and the op is exported from `jax_flydsl/ops/__init__.py`.

## Licensing

The project is Apache-2.0 ([`LICENSE`](LICENSE)); contributions are under the same license. New Python files
start with `# SPDX-License-Identifier: Apache-2.0`. A kernel vendored or forked from another project keeps its
original SPDX line and copyright notices, records the repository, path and commit it came from and every
change you made in its header, and is added to [`jax_flydsl/THIRD_PARTY_NOTICES.md`](jax_flydsl/THIRD_PARTY_NOTICES.md). Do not copy code whose license you have not
checked.
