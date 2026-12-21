use clap::Parser;
use std::sync::Arc;
use tracing::info;
use tracing_subscriber::EnvFilter;

use bgustinfer::engine::{validate_backend_url, InferenceEngine};
use bgustinfer::server::run_server;

#[derive(Parser, Debug)]
#[command(author, version, about = "bgustinfer - High Performance Standalone & Embedded Native LLM Engine", long_about = None)]
struct Args {
    #[arg(short, long, default_value = "8000")]
    port: u16,

    #[arg(short, long)]
    model: Option<String>,

    #[arg(long, default_value = "http://127.0.0.1:8085")]
    backend_url: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let args = Args::parse();

    // Anti self-loop guard: refuse to start if the backend points at our own
    // listen port, otherwise every inference request would recurse into this
    // same server and stack overflow.
    validate_backend_url(&args.backend_url, args.port)?;

    info!("⚡ Starting bgustinfer engine (Standalone CLI mode)");
    info!("🔗 Upstream llama.cpp backend: {}", args.backend_url);
    if let Some(m) = &args.model {
        info!("📦 Target GGUF Model: {}", m);
    }

    let engine = Arc::new(InferenceEngine::new(
        args.model.as_deref(),
        Some(&args.backend_url),
    ));

    run_server(engine, args.port).await?;

    Ok(())
}
