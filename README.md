# `bgustinfer`

[![Crates.io](https://img.shields.io/crates/v/bgustinfer.svg)](https://crates.io/crates/bgustinfer) [![Docs.rs](https://docs.rs/bgustinfer/badge.svg)](https://docs.rs/bgustinfer) [![License](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Commercial-orange.svg)](./LICENSE) [![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org) [![GitHub](https://img.shields.io/badge/github-B--GUST%2Fbgustinfer-181717.svg)](https://github.com/B-GUST/bgustinfer) [![Showcase](https://img.shields.io/badge/showcase-bgustops.com-f97316.svg)](https://bgustops.com/portfolio/bgustinfer) [![Docs](https://img.shields.io/badge/docs-mdBook-blue.svg)](https://bgustops.com/docs)

**High-performance OpenAI & Ollama-compatible inference server in pure Rust for `bgustssm` (`.bssm` Hybrid Mamba-2 / SSM) models, featuring Zero-Downtime Hot-Swap, Git-like Neural State Snapshots, Selective Background Suspension, and Dynamic Context Profiling.**

---

## Features

- **OpenAI & Ollama Compatible HTTP API (`Axum`)** — Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and streaming SSE responses with interactive Swagger UI (`utoipa`).
- **Zero-Downtime Model Hot-Swap** — Atomically reload or swap `.bssm` models without dropping active HTTP connections.
- **Git for Neural States (BF16/FP16 Snapshots)** — Branch, checkpoint, diff, and restore $O(1)$ recurrent SSM states across multi-turn sessions.
- **Selective Background Suspension Reaper** — Automatically serializes idle session states to NVMe with CRC32 integrity verification and auto-resumes on demand.
- **Dynamic Context Profiling & Paged KV Cache** — Adaptive sliding-window profiling and paged KV-cache management for hybrid GQA + Mamba-2 layers.
- **Prometheus Telemetry** — Real-time throughput (`tok/s`), latency histograms, active sessions, and memory residency metrics.

## Installation & Quickstart

```bash
cargo install bgustinfer
# Or add as a dependency
cargo add bgustinfer
```

Start the server with a `.bssm` model:

```bash
bgustinfer --model ./qwen2.5-0.5b-hybrid12-iq4xs.bssm --tokenizer ./tokenizer.json --port 8080
```

Query via standard OpenAI API:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"bgust-hybrid","messages":[{"role":"user","content":"Hello from Rust!"}]}'
```

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `BGUST_INFER_PORT` | `8080` | HTTP bind port |
| `BGUST_MODEL_PATH` | — | Path to default `.bssm` checkpoint |
| `BGUST_TOKENIZER_PATH` | — | Path to Hugging Face `tokenizer.json` |
| `BGUST_IDLE_SUSPEND_SECS` | `300` | Seconds before idle sessions suspend to disk |
| `RUST_LOG` | `info,bgustinfer=debug` | Structured log filter |

## Attributions & Credits

- [`bgustssm`](https://github.com/B-GUST/bgustssm) (Apache-2.0) — Native Rust/C11/CUDA inference engine
- [`vLLM`](https://github.com/vllm-project/vllm) (Apache-2.0) — Inspiration for PagedAttention KV-cache management (`paged_kv_cache.rs`)
- [`SGLang`](https://github.com/sgl-project/sglang) (Apache-2.0) — Inspiration for RadixAttention prefix-sharing (`radix_attention.rs`)
- [`axum`](https://github.com/tokio-rs/axum), [`tokio`](https://github.com/tokio-rs/tokio), [`utoipa`](https://github.com/juhaku/utoipa), [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers) (MIT / Apache-2.0)

---

## Contributing

Contributions from the open-source community are warmly welcome!

1. Fork this repository and create a branch (`git checkout -b feat/your-improvement`).
2. Run formatting, linting, and tests before opening a PR:
   ```bash
   cargo fmt --check
   CARGO_BUILD_JOBS=2 cargo clippy -j 2 --all-targets
   CARGO_BUILD_JOBS=2 cargo test -j 2
   ```
3. Follow the guidelines in [`CONTRIBUTING.md`](./CONTRIBUTING.md) and never commit `.env` files, credentials, or binary model weights.
4. Open a Pull Request describing **why** the change matters, **what** changed, and **how** it was tested.

---

## License

Dual-licensed under **AGPL-3.0-only** ([`LICENSE`](./LICENSE)) and the optional **B-GUST Commercial License** ([`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)).
