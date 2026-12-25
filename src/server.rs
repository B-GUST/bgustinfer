use axum::{
    body::Body,
    extract::{State, WebSocketUpgrade},
    http::{header, StatusCode},
    middleware,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use bgust_common::auth::auth_middleware;
use bgust_common::config::cors_layer;
use bgust_common::registry::{RegistryStore, ServiceRegistration};
use serde::Deserialize;
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::Arc;
use tracing::{info, warn};

use crate::engine::{ChatCompletionRequest, ChatCompletionResponse, ChatMessage, InferenceEngine};
use crate::metrics::Metrics;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<InferenceEngine>,
    /// Telemetría Prometheus (D019): contadores atómicos del motor,
    /// compartida entre handlers vía `Arc`.
    pub metrics: Arc<Metrics>,
}

#[derive(Debug, Deserialize)]
pub struct ModelSwapRequest {
    pub bssm_path: String,
    pub tokenizer_path: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct StateCommitRequest {
    pub branch: String,
    pub note: Option<String>,
    /// Optional state compression precision: `"f32"` (default), `"bf16"`, or `"fp16"` (50% RAM).
    pub precision: Option<String>,
    /// Optional deterministic seed enabling unbiased stochastic rounding for BF16/FP16.
    pub stochastic_seed: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct StateCheckoutRequest {
    pub branch: String,
}

#[derive(Debug, Deserialize, Default)]
pub struct StateReapRequest {
    /// Optional explicit memory pressure override (`0.0..=1.0`); defaults to live `/proc/meminfo`.
    pub memory_pressure: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaGenerateRequest {
    pub model: String,
    pub prompt: String,
    pub system: Option<String>,
    pub stream: Option<bool>,
    pub options: Option<OllamaGenerateOptions>,
}

#[derive(Debug, Deserialize)]
pub struct OllamaGenerateOptions {
    pub num_predict: Option<usize>,
    pub temperature: Option<f32>,
}

pub fn parse_ollama_chat_messages(payload: &Value) -> Vec<ChatMessage> {
    let parsed: Vec<ChatMessage> = payload
        .get("messages")
        .and_then(|m| m.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|msg| {
                    let role = msg.get("role")?.as_str()?.to_string();
                    let content = msg
                        .get("content")
                        .and_then(|c| c.as_str())
                        .map(|s| s.to_string());
                    Some(ChatMessage {
                        role,
                        content,
                        tool_calls: None,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    if parsed.is_empty() {
        vec![ChatMessage {
            role: "user".to_string(),
            content: Some("Hello".to_string()),
            tool_calls: None,
        }]
    } else {
        parsed
    }
}

pub fn create_router(engine: Arc<InferenceEngine>) -> Router {
    let state = AppState {
        engine,
        metrics: Arc::new(Metrics::new()),
    };

    let protected = Router::new()
        .route("/v1/models", get(models_handler))
        .route("/v1/models/swap", post(models_swap_handler))
        .route("/v1/state/commit", post(state_commit_handler))
        .route("/v1/state/checkout", post(state_checkout_handler))
        .route("/v1/state/branches", get(state_branches_handler))
        .route("/v1/state/reap", post(state_reap_handler))
        .route("/v1/context/profile", get(context_profile_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/ws/models", get(ws_models_handler))
        .route("/api/tags", get(ollama_tags_handler))
        .route("/api/chat", post(ollama_chat_handler))
        .route("/api/generate", post(ollama_generate_handler))
        .route("/v1/infer/stats", get(stats_handler))
        .layer(middleware::from_fn(auth_middleware));

    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .merge(protected)
        .layer(cors_layer())
        .with_state(state)
}

async fn health_handler() -> &'static str {
    "OK - bgustinfer native engine active"
}

/// `GET /metrics` (público, sin JWT): exposición Prometheus v0.0.4 con los
/// contadores atómicos del motor. El label `backend` distingue el modo
/// llama.cpp HTTP (`llama-http`) del backend SSM nativo (`bgustssm`).
async fn metrics_handler(State(state): State<AppState>) -> Response {
    let backend_label = if state.engine.has_ssm_backend().await {
        "bgustssm"
    } else {
        "llama-http"
    };
    let body = state.metrics.render_prometheus(backend_label);

    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn stats_handler(State(state): State<AppState>) -> Json<Value> {
    Json(state.engine.get_stats().await)
}

async fn models_swap_handler(
    State(state): State<AppState>,
    Json(req): Json<ModelSwapRequest>,
) -> Result<Json<crate::engine::HotSwapReport>, (StatusCode, String)> {
    state
        .engine
        .hot_swap_bssm(&req.bssm_path, req.tokenizer_path.as_deref())
        .await
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("Model hot-swap failed: {e}")))
}

async fn state_commit_handler(
    State(state): State<AppState>,
    Json(req): Json<StateCommitRequest>,
) -> Result<Json<crate::engine::StateBranchInfo>, (StatusCode, String)> {
    let precision = match req.precision.as_deref() {
        None => bgustssm::StatePrecision::F32,
        Some(raw) => bgustssm::StatePrecision::parse_str(raw).ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                format!("Unsupported state precision '{raw}' (expected f32, bf16, or fp16)"),
            )
        })?,
    };
    state
        .engine
        .commit_state_branch_with_precision(
            &req.branch,
            req.note.as_deref(),
            precision,
            req.stochastic_seed,
        )
        .await
        .map(Json)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("State commit failed: {e}")))
}

async fn state_checkout_handler(
    State(state): State<AppState>,
    Json(req): Json<StateCheckoutRequest>,
) -> Result<Json<crate::engine::StateBranchInfo>, (StatusCode, String)> {
    state
        .engine
        .checkout_state_branch(&req.branch)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::NOT_FOUND, format!("State checkout failed: {e}")))
}

async fn state_branches_handler(
    State(state): State<AppState>,
) -> Json<Vec<crate::engine::StateBranchInfo>> {
    Json(state.engine.list_state_branches().await)
}

async fn state_reap_handler(
    State(state): State<AppState>,
    body: Option<Json<StateReapRequest>>,
) -> Result<Json<crate::engine::StateReapReport>, (StatusCode, String)> {
    let pressure = body.and_then(|Json(r)| r.memory_pressure);
    state
        .engine
        .reap_idle_states(pressure, None, None)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("State reap failed: {e}")))
}

async fn context_profile_handler(
    State(state): State<AppState>,
) -> Json<bgustssm::ContextProfileSnapshot> {
    Json(state.engine.context_profile_snapshot(None).await)
}

async fn models_handler(State(state): State<AppState>) -> Json<Value> {
    let minio_models = state
        .engine
        .minio_registry
        .list_minio_models()
        .await
        .unwrap_or_default();
    let data: Vec<Value> = minio_models
        .into_iter()
        .map(|m| {
            serde_json::json!({
                "id": m.name,
                "filename": m.filename,
                "object": "model",
                "created": 1785785000,
                "owned_by": "minio-bgustinfer",
                "status": if m.is_downloaded { "ready_on_ssd" } else { "available_in_minio" }
            })
        })
        .collect();

    Json(serde_json::json!({
        "object": "list",
        "data": data
    }))
}

async fn ws_models_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(|mut socket| async move {
        let stats = state.engine.get_stats().await;
        let msg = serde_json::json!({
            "event": "vram_status",
            "data": stats
        })
        .to_string();
        let _ = socket.send(axum::extract::ws::Message::Text(msg)).await;
    })
}

fn sse_stream_response(handle: crate::engine::ChatStreamHandle) -> Response {
    let stream = handle.into_bytes_stream();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Estimación de tokens generados para `tokens_generated_total`: palabras
/// separadas por espacios en el contenido de las choices (los backends
/// upstream no siempre devuelven `usage`). Solo la ruta no-streaming
/// materializa el contenido completo, por lo que es la única que se
/// contabiliza.
fn estimate_completion_tokens(resp: &ChatCompletionResponse) -> u64 {
    resp.choices
        .iter()
        .filter_map(|choice| choice.message.content.as_deref())
        .map(|content| content.split_whitespace().count() as u64)
        .sum()
}

fn elapsed_ms_since(started: std::time::Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, (StatusCode, String)> {
    let metrics = state.metrics.clone();
    metrics.record_request_start();
    let started = std::time::Instant::now();

    let result = if req.stream.unwrap_or(false) {
        match state.engine.chat_completion_stream(req).await {
            Ok(handle) => Ok(sse_stream_response(handle)),
            Err(e) => Err((StatusCode::BAD_GATEWAY, format!("Inference stream error: {e}"))),
        }
    } else {
        match state.engine.chat_completion(req).await {
            Ok(resp) => {
                metrics.add_tokens(estimate_completion_tokens(&resp));
                Ok(Json(resp).into_response())
            }
            Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Inference error: {e}"))),
        }
    };

    metrics.observe_inference_duration_ms(elapsed_ms_since(started));
    if result.is_err() {
        metrics.record_request_error();
    }
    metrics.record_request_end();
    result
}

async fn ollama_tags_handler(State(state): State<AppState>) -> Json<Value> {
    let minio_models = state
        .engine
        .minio_registry
        .list_minio_models()
        .await
        .unwrap_or_default();
    let models: Vec<Value> = minio_models
        .into_iter()
        .map(|m| {
            serde_json::json!({
                "name": format!("{}:latest", m.name),
                "modified_at": "2026-08-03T15:00:00Z",
                "size": m.size_bytes,
                "digest": format!("sha256:{}", m.name),
                "details": {
                    "format": "gguf",
                    "family": "llm",
                    "quantization_level": "Q4_K_M"
                }
            })
        })
        .collect();

    Json(serde_json::json!({ "models": models }))
}

async fn ollama_chat_handler(
    State(state): State<AppState>,
    Json(payload): Json<Value>,
) -> Result<Response, (StatusCode, String)> {
    let model = payload["model"]
        .as_str()
        .unwrap_or("qwen2.5-coder-3b-instruct")
        .to_string();
    let stream = payload.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let messages = parse_ollama_chat_messages(&payload);

    let req = ChatCompletionRequest {
        model: model.clone(),
        messages,
        max_tokens: payload
            .get("options")
            .and_then(|o| o.get("num_predict"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .or(Some(256)),
        temperature: payload
            .get("options")
            .and_then(|o| o.get("temperature"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or(Some(0.7)),
        stream: Some(stream),
    };

    if stream {
        match state.engine.chat_completion_stream(req).await {
            Ok(handle) => Ok(sse_stream_response(handle)),
            Err(e) => Err((StatusCode::BAD_GATEWAY, format!("Inference stream failure: {e}"))),
        }
    } else {
        match state.engine.chat_completion(req).await {
            Ok(resp) => {
                let reply = resp
                    .choices
                    .first()
                    .and_then(|c| c.message.content.clone())
                    .unwrap_or_default();

                Ok(Json(serde_json::json!({
                    "model": model,
                    "message": {
                        "role": "assistant",
                        "content": reply
                    },
                    "done": true
                }))
                .into_response())
            }
            Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Inference failure: {e}"))),
        }
    }
}

async fn ollama_generate_handler(
    State(state): State<AppState>,
    Json(payload): Json<OllamaGenerateRequest>,
) -> Result<Response, (StatusCode, String)> {
    let mut messages = Vec::new();
    if let Some(sys) = payload.system {
        if !sys.trim().is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(sys),
                tool_calls: None,
            });
        }
    }
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(payload.prompt),
        tool_calls: None,
    });

    let stream = payload.stream.unwrap_or(false);
    let req = ChatCompletionRequest {
        model: payload.model.clone(),
        messages,
        max_tokens: payload
            .options
            .as_ref()
            .and_then(|o| o.num_predict)
            .or(Some(256)),
        temperature: payload
            .options
            .as_ref()
            .and_then(|o| o.temperature)
            .or(Some(0.7)),
        stream: Some(stream),
    };

    if stream {
        match state.engine.chat_completion_stream(req).await {
            Ok(handle) => Ok(sse_stream_response(handle)),
            Err(e) => Err((StatusCode::BAD_GATEWAY, format!("Inference stream failure: {e}"))),
        }
    } else {
        match state.engine.chat_completion(req).await {
            Ok(resp) => {
                let reply = resp
                    .choices
                    .first()
                    .and_then(|c| c.message.content.clone())
                    .unwrap_or_default();

                Ok(Json(serde_json::json!({
                    "model": payload.model,
                    "response": reply,
                    "done": true
                }))
                .into_response())
            }
            Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Inference failure: {e}"))),
        }
    }
}

pub async fn run_server(engine: Arc<InferenceEngine>, port: u16) -> anyhow::Result<()> {
    // Background selective suspension & idle page tuning reaper
    let reaper_engine = Arc::clone(&engine);
    let reaper_interval_secs: u64 = std::env::var("BGUST_STATE_REAPER_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15)
        .max(1);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(reaper_interval_secs));
        interval.tick().await;
        loop {
            interval.tick().await;
            match reaper_engine.reap_idle_states(None, None, None).await {
                Ok(rep) if rep.compressed_branches > 0 || rep.suspended_branches > 0 => {
                    info!(
                        "🧹 [bgustinfer] Background reaper: compressed={} suspended={} freed={} B idle_pages={}",
                        rep.compressed_branches,
                        rep.suspended_branches,
                        rep.ram_freed_bytes,
                        rep.idle_pages_tuned
                    );
                }
                Ok(_) => {}
                Err(e) => warn!("⚠️ [bgustinfer] Background state reaper error: {e}"),
            }
        }
    });

    let app = create_router(engine);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));

    let reg = ServiceRegistration {
        name: "bgustinfer".to_string(),
        base_url: format!("http://127.0.0.1:{port}"),
        health_path: "/health".to_string(),
        openapi_path: String::new(),
        description: "AI Inference Gateway + llama.cpp HTTP Engine".to_string(),
        tags: vec!["inference".to_string(), "llm".to_string()],
        pid: Some(std::process::id()),
        started_at: String::new(),
    };
    if let Err(e) = RegistryStore::default().register(reg) {
        warn!("⚠️ [bgustinfer] Could not register in RegistryStore: {e}");
    }

    info!("🚀 [bgustinfer] Server listening on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_ollama_chat_messages_preserves_full_history() {
        let payload = serde_json::json!({
            "model": "qwen2.5",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Follow up"}
            ]
        });

        let msgs = parse_ollama_chat_messages(&payload);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[1].content.as_deref(), Some("First question"));
        assert_eq!(msgs[3].content.as_deref(), Some("Follow up"));
    }

    #[tokio::test]
    async fn test_router_health_public_and_protected_requires_jwt() {
        let engine = Arc::new(InferenceEngine::new(None, Some("http://127.0.0.1:8085")));
        let app = create_router(engine);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = reqwest::Client::new();
        let health = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(health.status().as_u16(), 200);

        // D019: /metrics es público y expone el formato Prometheus v0.0.4.
        let metrics = client
            .get(format!("http://{addr}/metrics"))
            .send()
            .await
            .unwrap();
        assert_eq!(metrics.status().as_u16(), 200);
        assert_eq!(
            metrics
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default(),
            "text/plain; version=0.0.4; charset=utf-8"
        );
        let metrics_body = metrics.text().await.unwrap();
        assert!(metrics_body.contains("# TYPE requests_total counter"));
        assert!(metrics_body.contains("requests_total{backend=\"llama-http\"} 0"));

        let unauth = client
            .get(format!("http://{addr}/v1/infer/stats"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status().as_u16(), 401);

        let token = bgust_common::auth::create_jwt("test-user").unwrap();
        let authed = client
            .get(format!("http://{addr}/v1/infer/stats"))
            .bearer_auth(token)
            .send()
            .await
            .unwrap();
        assert_eq!(authed.status().as_u16(), 200);

        server.abort();
    }

    #[tokio::test]
    async fn test_router_serves_native_quantized_bssm_end_to_end() {
        use bgustssm::{
            quantize_bssm_file, write_bssm_file, DType, ModelArch, ModelConfig, TensorInput,
            FLAG_TIED_EMBEDDINGS,
        };

        let d_model = 32usize;
        let expand = 2usize;
        let d_inner = d_model * expand;
        let d_state = 8usize;
        let d_conv = 4usize;
        let dt_rank = 32usize;
        let vocab_size = 64usize;

        let f32_bytes = |len: usize, seed: f32| -> Vec<u8> {
            (0..len)
                .flat_map(|i| (((i as f32 * 0.11 + seed).sin()) * 0.1).to_le_bytes())
                .collect()
        };
        let ones = |len: usize| -> Vec<u8> {
            vec![1.0f32; len]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };

        let cfg = ModelConfig {
            arch: ModelArch::Mamba2,
            quant: DType::F32,
            n_layers: 1,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: expand as u32,
            n_heads: 4,
            vocab_size: vocab_size as u32,
            flags: FLAG_TIED_EMBEDDINGS,
        };
        let owned: Vec<(&str, Vec<u64>, Vec<u8>)> = vec![
            (
                "backbone.embeddings.weight",
                vec![vocab_size as u64, d_model as u64],
                f32_bytes(vocab_size * d_model, 0.1),
            ),
            ("backbone.norm_f.weight", vec![d_model as u64], ones(d_model)),
            (
                "backbone.layers.0.norm.weight",
                vec![d_model as u64],
                ones(d_model),
            ),
            (
                "backbone.layers.0.mixer.in_proj.weight",
                vec![(2 * d_inner) as u64, d_model as u64],
                f32_bytes(2 * d_inner * d_model, 0.2),
            ),
            (
                "backbone.layers.0.mixer.conv1d.weight",
                vec![d_inner as u64, d_conv as u64],
                f32_bytes(d_inner * d_conv, 0.3),
            ),
            (
                "backbone.layers.0.mixer.x_proj.weight",
                vec![(dt_rank + 2 * d_state) as u64, d_inner as u64],
                f32_bytes((dt_rank + 2 * d_state) * d_inner, 0.4),
            ),
            (
                "backbone.layers.0.mixer.dt_proj.weight",
                vec![d_inner as u64, dt_rank as u64],
                f32_bytes(d_inner * dt_rank, 0.5),
            ),
            (
                "backbone.layers.0.mixer.A_log",
                vec![d_inner as u64, d_state as u64],
                f32_bytes(d_inner * d_state, 0.6),
            ),
            (
                "backbone.layers.0.mixer.out_proj.weight",
                vec![d_model as u64, d_inner as u64],
                f32_bytes(d_model * d_inner, 0.7),
            ),
        ];

        let f32_tmp = tempfile::NamedTempFile::new().unwrap();
        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput {
                name: n,
                dtype: DType::F32,
                shape: sh,
                data: d,
            })
            .collect();
        write_bssm_file(f32_tmp.path(), &cfg, &inputs).unwrap();

        let q4_tmp = tempfile::NamedTempFile::new().unwrap();
        quantize_bssm_file(f32_tmp.path(), q4_tmp.path(), DType::Q4_0).unwrap();

        let engine = Arc::new(
            InferenceEngine::with_bssm(q4_tmp.path().to_str().unwrap(), None).unwrap(),
        );
        let app = create_router(engine);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = reqwest::Client::new();
        let token = bgust_common::auth::create_jwt("ssm-user").unwrap();

        // 1. Check /v1/infer/stats reports native bgustssm + O(1) arena + SIMD backend
        let stats: serde_json::Value = client
            .get(format!("http://{addr}/v1/infer/stats"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stats["ssm"]["quant"], "Q4_0");
        assert!(stats["ssm"]["o1_state_arena_bytes"].as_u64().unwrap() > 0);

        // 2. Check /v1/chat/completions executes in-process with zero llama-server
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .bearer_auth(&token)
            .json(&serde_json::json!({
                "model": "q4_test",
                "messages": [{"role": "user", "content": "hello ssm"}],
                "max_tokens": 4,
                "temperature": 0.0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        let body: serde_json::Value = resp.json().await.unwrap();
        assert!(body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .starts_with("tokens:["));

        server.abort();
    }
}
