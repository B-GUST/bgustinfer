use clap::{Parser, ValueEnum};
use std::sync::Arc;
use tracing::info;
use tracing_subscriber::EnvFilter;

use bgustinfer::engine::{validate_backend_url, InferenceEngine};
use bgustinfer::server::run_server;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendKind {
    LlamaHttp,
    Bgustssm,
}

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "bgustinfer - High Performance Standalone & Embedded Native LLM/SSM Engine"
)]
struct Args {
    #[arg(short, long, default_value = "8000")]
    port: u16,

    #[arg(short, long)]
    model: Option<String>,

    /// Execution backend: upstream llama.cpp HTTP server or embedded native bgustssm engine.
    #[arg(long, value_enum, default_value_t = BackendKind::LlamaHttp)]
    backend: BackendKind,

    #[arg(long, default_value = "http://127.0.0.1:8085")]
    backend_url: String,

    /// Path to `.bssm` weight container (required when `--backend bgustssm`).
    #[arg(long)]
    bssm_model: Option<String>,

    /// Optional path to Hugging Face `tokenizer.json` for `--backend bgustssm`.
    #[arg(long)]
    tokenizer: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();

    let engine = match args.backend {
        BackendKind::LlamaHttp => {
            validate_backend_url(&args.backend_url, args.port)?;
            info!("⚡ Starting bgustinfer engine (llama-http gateway mode)");
            info!("🔗 Upstream llama.cpp backend: {}", args.backend_url);
            if let Some(m) = &args.model {
                info!("📦 Target GGUF Model: {}", m);
            }
            Arc::new(InferenceEngine::new(
                args.model.as_deref(),
                Some(&args.backend_url),
            ))
        }
        BackendKind::Bgustssm => {
            let bssm_path = args.bssm_model.as_deref().ok_or_else(|| {
                anyhow::anyhow!("--bssm-model <PATH> is required when --backend bgustssm")
            })?;
            info!(
                "⚡ Starting bgustinfer engine (native bgustssm Rust+C11/{} mode)",
                bgustssm::simd_backend_name()
            );
            info!("📦 Loading .bssm model: {}", bssm_path);
            Arc::new(InferenceEngine::with_bssm(
                bssm_path,
                args.tokenizer.as_deref(),
            )?)
        }
    };

    run_server(engine, args.port).await?;

    Ok(())
}
