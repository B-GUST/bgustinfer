# `bgustinfer` ⚡

**Motor Nativo de Inferencia y Fine-Tuning de LLMs en Rust con Aceleración CUDA / C++**

`bgustinfer` es el motor nativo del ecosistema `bgustecosystem` diseñado para funcionar tanto en **modo standalone** (reemplazando ejecutables como Ollama o llama-server con rendimiento superior) como **modo embebido** dentro de `bgustforge` u otros microservicios en Rust.

---

## 🌟 Características Clave

1. **Dual Deployment Mode (Standalone & Embedded)**:
   - **Standalone CLI**: Ejecutable `bgustinfer` independiente con API OpenAI (`/v1/chat/completions`) y Ollama (`/api/chat`).
   - **Embedded Library**: Crate de Rust importable directamente (`use bgustinfer::InferenceEngine`) sin procesos HTTP intermedios.

2. **Radix Attention Tree (Reuso de Prompts Sub-Milisegundo)**:
   Mantiene un árbol de prefijos en memoria Rust para reutilizar la atención de prompts frecuentes (prompts de sistema de OpenCode, definiciones de herramientas) sin re-computar tensores en la GPU.

3. **Paged KV Cache Virtualizada**:
   Administra la memoria KV en bloques virtuales fijos para prevenir la fragmentación de VRAM y soportar múltiples sesiones concurrentes.

4. **Direct FFI Binding**:
   Se vincula dinámicamente con `libllama.so` y `libggml-cuda.so` directamente en espacio de proceso.

5. **Compatibilidad Estándar de la Industria**:
   - **OpenAI API**: `/v1/models`, `/v1/chat/completions` (con streaming SSE).
   - **Ollama API**: `/api/tags`, `/api/generate`, `/api/chat`.

---

## 🚦 Endpoints de la API

| Endpoint | Método | Formato | Descripción |
| :--- | :---: | :---: | :--- |
| `/v1/models` | `GET` | OpenAI | Lista modelos GGUF disponibles en el SSD |
| `/v1/chat/completions` | `POST` | OpenAI | Inferencia con streaming SSE |
| `/api/tags` | `GET` | Ollama | Lista modelos en formato Ollama |
| `/api/chat` | `POST` | Ollama | Chat completion en formato Ollama |
| `/v1/infer/stats` | `GET` | Native | Estadísticas de VRAM, Radix Tree y Paged KV |
| `/health` | `GET` | Native | Estado de salud del motor |
| `/metrics` | `GET` | Prometheus | Telemetría Prometheus v0.0.4 (requests, tokens, duración) |

---

## 🚀 Uso Rápido (Standalone)

```bash
# Iniciar el motor en el puerto 8000 cargando un modelo GGUF
# Ruta portable: define BGUST_MODELS_DIR (p. ej. ~/.local/share/bgust/models)
# o usa una ruta relativa como ./models/<modelo>.gguf
cargo run -p bgustinfer -- --model $BGUST_MODELS_DIR/qwen2.5-coder-3b-instruct-q4_k_m.gguf --port 8000

# Telemetría del motor (Prometheus v0.0.4, endpoint público)
curl http://127.0.0.1:8000/metrics
```

---

## 📜 Licencia (D019 — Doble Licencia)

`bgustinfer` se distribuye bajo **doble licencia**, a elección del usuario:

1. **GNU AGPL-3.0-only** — texto completo en [`LICENSE`](LICENSE).
2. **B-GUST Commercial License** — términos comerciales en
   [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)
   (contacto: `services@bgustops.com` · <https://bgustops.com>).

La atribución de componentes de terceros (`bgustssm`, `Axum`, `Tokio`,
`llama.cpp`, `MinIO`) está en [`NOTICE`](NOTICE).
