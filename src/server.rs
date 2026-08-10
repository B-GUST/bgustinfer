use axum::{
    extract::{ws::WebSocketUpgrade, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::Arc;
use tracing::info;
use tower_http::cors::{Any, CorsLayer};

use crate::engine::{ChatCompletionRequest, InferenceEngine};

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<InferenceEngine>,
}

pub fn create_router(engine: Arc<InferenceEngine>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let state = AppState { engine };

    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/ws/models", get(ws_models_handler))
        .route("/api/tags", get(ollama_tags_handler))
        .route("/api/chat", post(ollama_chat_handler))
        .route("/v1/infer/stats", get(stats_handler))
        .layer(cors)
        .with_state(state)
}

async fn health_handler() -> &'static str {
    "OK - bgustinfer native engine active"
}

async fn stats_handler(State(state): State<AppState>) -> Json<Value> {
    Json(state.engine.get_stats().await)
}

async fn models_handler(State(state): State<AppState>) -> Json<Value> {
    let minio_models = state.engine.minio_registry.list_minio_models().await.unwrap_or_default();
    let data: Vec<Value> = minio_models.into_iter().map(|m| {
        serde_json::json!({
            "id": m.name,
            "filename": m.filename,
            "object": "model",
            "created": 1785785000,
            "owned_by": "minio-bgustinfer",
            "status": if m.is_downloaded { "ready_on_ssd" } else { "available_in_minio" }
        })
    }).collect();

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
        }).to_string();
        let _ = socket.send(axum::extract::ws::Message::Text(msg)).await;
    })
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    match state.engine.chat_completion(req).await {
        Ok(resp) => Ok(Json(resp)),
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Inference error: {:?}", e))),
    }
}

async fn ollama_tags_handler(State(state): State<AppState>) -> Json<Value> {
    let minio_models = state.engine.minio_registry.list_minio_models().await.unwrap_or_default();
    let models: Vec<Value> = minio_models.into_iter().map(|m| {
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
    }).collect();

    Json(serde_json::json!({ "models": models }))
}

async fn ollama_chat_handler(
    State(state): State<AppState>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, (StatusCode, String)> {
    let prompt = payload["messages"].as_array()
        .and_then(|arr| arr.last())
        .and_then(|msg| msg["content"].as_str())
        .unwrap_or("Hello");

    let req = ChatCompletionRequest {
        model: payload["model"].as_str().unwrap_or("qwen2.5-coder-3b-instruct").to_string(),
        messages: vec![crate::engine::ChatMessage {
            role: "user".to_string(),
            content: Some(prompt.to_string()),
            tool_calls: None,
        }],
        max_tokens: Some(256),
        temperature: Some(0.7),
        stream: Some(false),
    };

    match state.engine.chat_completion(req).await {
        Ok(resp) => {
            let reply = resp.choices.first()
                .map(|c| c.message.content.clone())
                .unwrap_or_default();

            Ok(Json(serde_json::json!({
                "model": payload["model"],
                "created_at": "2026-08-03T15:00:00Z",
                "message": {
                    "role": "assistant",
                    "content": reply
                },
                "done": true
            })))
        }
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Inference failure: {:?}", e))),
    }
}

pub async fn run_server(engine: Arc<InferenceEngine>, port: u16) -> anyhow::Result<()> {
    let app = create_router(engine);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!("🚀 [bgustinfer] Server listening on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
