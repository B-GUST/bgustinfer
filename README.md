# `bgustinfer`

**Native Rust Inference Server for `bgustssm` (`.bssm` O(1) Hybrid SSM) & `llama.cpp` HTTP, featuring Zero-Downtime Hot-Swap, Git for Neural States (BF16/FP16), Selective Background Suspension, Dynamic Context Profiling, and Prometheus Telemetry.**

---

## Key Capabilities

1. **Dual Backend Mode (`--backend bgustssm` | `--backend llama-http`)**:
   - **Native `bgustssm`**: embeds the Rust+C11/SIMD Mamba-2 / Hybrid GQA-SWA engine directly in-process with zero external daemons.
   - **Gateway `llama-http`**: OpenAI (`/v1/chat/completions` + SSE) and Ollama (`/api/chat`, `/api/generate`, `/api/tags`) compatible gateway with `PagedKvCache` and `RadixAttentionTree`.
2. **Zero-Downtime Model Hot-Swap (`POST /v1/models/swap`)**:
   - Loads and CRC32-verifies the new `.bssm` container *before* acquiring the write lock, guaranteeing automatic rollback if validation fails.
3. **Git for Neural States (`POST /v1/state/commit`, `/checkout`, `GET /v1/state/branches`)**:
   - Branch, snapshot and restore O(1) recurrent SSM states in milliseconds, with selectable precision (`f32`, `bf16`, `fp16` — `2.0×` RAM reduction) and deterministic unbiased stochastic rounding (`stochastic_seed`).
4. **Live Dynamic Context Profiling (`GET /v1/context/profile`)**:
   - Profiles Shannon logit entropy, sliding-window repetition ratio, context length and live Linux `/proc/meminfo` pressure via `bgustssm::DynamicContextProfiler`.
5. **Selective Background Suspension & Idle Page Tuning (`POST /v1/state/reap` + Background Reaper)**:
   - Periodic background Tokio reaper (`BGUST_STATE_REAPER_INTERVAL_SECS`, default `15s`) compresses idle `HotRam` (`F32`) branches to `CompressedRam` (`BF16`/`FP16`), suspends aged branches to checksum-verified (`BSSP` + FNV1a-32) disk files (`SuspendedDisk`, `ram_bytes = 0`), tunes cold `mmap` weight pages (`madvise(MADV_COLD/MADV_DONTNEED)`), and **transparently auto-resumes** suspended branches on `/v1/state/checkout`.
6. **Prometheus Telemetry (`GET /metrics`)**:
   - Public Prometheus v0.0.4 exposition (`requests_total`, `requests_errors_total`, `tokens_generated_total`, `active_requests`, latency histograms) labeled by active backend.

---

## API Surface

| Endpoint | Method | Auth | Description |
|---|:---:|:---:|---|
| `/health` | `GET` | Public | Health check |
| `/metrics` | `GET` | Public | Prometheus v0.0.4 metrics |
| `/v1/chat/completions` | `POST` | JWT | OpenAI-compatible chat inference (native `.bssm` or SSE stream) |
| `/v1/models` | `GET` | JWT | Available models in local cache / MinIO |
| `/v1/models/swap` | `POST` | JWT | Atomic zero-downtime `.bssm` hot-swap (`{ "bssm_path", "tokenizer_path" }`) |
| `/v1/state/commit` | `POST` | JWT | Commit O(1) SSM state branch (`branch`, `note`, `precision`, `stochastic_seed`) |
| `/v1/state/checkout` | `POST` | JWT | Restore branch into O(1) arena (transparently auto-resumes from disk if suspended) |
| `/v1/state/branches` | `GET` | JWT | List branches with residency tier (`hot_ram` / `compressed_ram` / `suspended_disk`) and RAM bytes |
| `/v1/state/reap` | `POST` | JWT | Trigger on-demand selective compression/suspension & idle page tuning |
| `/v1/context/profile` | `GET` | JWT | Live `DynamicContextProfiler` telemetry & policy recommendation |
| `/v1/infer/stats` | `GET` | JWT | Paged KV, Radix Tree & backend stats |
| `/api/tags`, `/api/chat`, `/api/generate` | `GET`/`POST` | JWT | Ollama-compatible endpoints |

---

## Quickstart

```bash
# Run with native in-process bgustssm (.bssm) backend
JWT_SECRET="replace-with-32-plus-char-secret-key!!" \
./target/release/bgustinfer \
  --port 8000 \
  --backend bgustssm \
  --bssm-model ./models/qwen2.5-0.5b-hybrid12-iq4xs.bssm \
  --tokenizer ./models/Qwen2.5-0.5B-Instruct/tokenizer.json

# Check Prometheus telemetry
curl http://127.0.0.1:8000/metrics
```

---

## License (Dual Open Source + Commercial)

`bgustinfer` is dual-licensed under:
1. **GNU AGPL-3.0-only** — see [LICENSE](./LICENSE).
2. **B-GUST Commercial License** — see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) (`services@bgustops.com` · <https://bgustops.com>).

Third-party attributions are listed in [NOTICE](./NOTICE).
