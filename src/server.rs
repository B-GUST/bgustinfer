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

use crate::engine::{ChatCompletionRequest, ChatMessage, InferenceEngine};

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<InferenceEngine>,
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
    let state = AppState { engine };

    let protected = Router::new()
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/ws/models", get(ws_models_handler))
        .route("/api/tags", get(ollama_tags_handler))
        .route("/api/chat", post(ollama_chat_handler))
        .route("/api/generate", post(ollama_generate_handler))
        .route("/v1/infer/stats", get(stats_handler))
        .layer(middleware::from_fn(auth_middleware));

    Router::new()
        .route("/health", get(health_handler))
        .merge(protected)
        .layer(cors_layer())
        .with_state(state)
}

async fn health_handler() -> &'static str {
    "OK - bgustinfer native engine active"
}

async fn stats_handler(State(state): State<AppState>) -> Json<Value> {
    Json(state.engine.get_stats().await)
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

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, (StatusCode, String)> {
    if req.stream.unwrap_or(false) {
        match state.engine.chat_completion_stream(req).await {
            Ok(handle) => Ok(sse_stream_response(handle)),
            Err(e) => Err((StatusCode::BAD_GATEWAY, format!("Inference stream error: {e}"))),
        }
    } else {
        match state.engine.chat_completion(req).await {
            Ok(resp) => Ok(Json(resp).into_response()),
            Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Inference error: {e}"))),
        }
    }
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
}
