use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tracing::info;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinioModelInfo {
    pub name: String,
    pub filename: String,
    pub size_bytes: u64,
    pub is_downloaded: bool,
}

pub struct MinioModelRegistry {
    pub minio_endpoint: String,
    pub bucket: String,
    pub local_models_dir: String,
    pub client: reqwest::Client,
}

impl MinioModelRegistry {
    pub fn new(minio_endpoint: &str, bucket: &str, local_models_dir: &str) -> Self {
        Self {
            minio_endpoint: minio_endpoint.to_string(),
            bucket: bucket.to_string(),
            local_models_dir: local_models_dir.to_string(),
            client: reqwest::Client::new(),
        }
    }

    pub async fn list_minio_models(&self) -> Result<Vec<MinioModelInfo>> {
        let url = format!("{}/{}?list-type=2", self.minio_endpoint, self.bucket);
        let res = self.client.get(&url).send().await?;

        if !res.status().is_success() {
            return Ok(self.fallback_model_list());
        }

        let body = res.text().await?;
        let mut models = Vec::new();

        for line in body.lines() {
            if line.contains("<Key>") && line.contains(".gguf") {
                let filename = line.replace("<Key>", "").replace("</Key>", "").trim().to_string();
                let name = filename.trim_end_matches(".gguf").to_string();
                let local_path = format!("{}/{}", self.local_models_dir, filename);
                let is_downloaded = Path::new(&local_path).exists();

                models.push(MinioModelInfo {
                    name,
                    filename,
                    size_bytes: 0,
                    is_downloaded,
                });
            }
        }

        if models.is_empty() {
            return Ok(self.fallback_model_list());
        }

        Ok(models)
    }

    fn fallback_model_list(&self) -> Vec<MinioModelInfo> {
        let conocidas = vec![
            "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
            "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            "DeepSeek-R1-Distill-Qwen-7B-IQ2_M.gguf",
            "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "Phi-4-mini-reasoning-Q4_K_M.gguf",
            "granite-3.0-3b-a800m-instruct-Q4_K_M.gguf",
            "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        ];

        conocidas.into_iter().map(|filename| {
            let name = filename.trim_end_matches(".gguf").to_string();
            let local_path = format!("{}/{}", self.local_models_dir, filename);
            let is_downloaded = Path::new(&local_path).exists();

            MinioModelInfo {
                name,
                filename: filename.to_string(),
                size_bytes: 0,
                is_downloaded,
            }
        }).collect()
    }

    pub async fn ensure_model_downloaded(&self, filename: &str) -> Result<String> {
        let local_path = format!("{}/{}", self.local_models_dir, filename);
        if Path::new(&local_path).exists() {
            info!("✅ [MinIO Registry] Model '{}' already present on SSD: {}", filename, local_path);
            return Ok(local_path);
        }

        info!("📥 [MinIO Registry] Model '{}' not on SSD. Streaming download from MinIO...", filename);
        let download_url = format!("{}/{}/{}", self.minio_endpoint, self.bucket, filename);
        let mut response = self.client.get(&download_url).send().await?;

        if !response.status().is_success() {
            return Err(anyhow!("MinIO download failed with HTTP status {}", response.status()));
        }

        let mut dest_file = File::create(&local_path).await?;
        while let Some(chunk) = response.chunk().await? {
            dest_file.write_all(&chunk).await?;
        }

        info!("🎉 [MinIO Registry] Successfully downloaded '{}' to SSD: {}", filename, local_path);
        Ok(local_path)
    }
}
