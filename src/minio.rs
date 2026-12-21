use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use tokio::fs::File;
use tokio::io::AsyncWriteExt;
use tracing::{info, warn};

/// Strict allow-list for model names: `^[A-Za-z0-9._-]{1,128}$`.
///
/// This runs on every `req.model` before any filesystem or HTTP access, so path
/// traversal sequences can never reach `MODELS_DIR`. `"."` and `".."` are made
/// of allowed characters but are path components, so they are rejected too.
pub fn validate_model_name(name: &str) -> Result<()> {
    let valid_len = (1..=128).contains(&name.len());
    let valid_charset = name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if !valid_len || !valid_charset || name == "." || name == ".." {
        return Err(anyhow!(
            "invalid model name '{}': must match ^[A-Za-z0-9._-]{{1,128}}$ and must not be a path component",
            name
        ));
    }
    Ok(())
}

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

    /// Resolves `filename` inside `MODELS_DIR`, refusing anything that escapes it.
    ///
    /// `validate_model_name` already forbids separators and `..`; the
    /// canonicalization check below is the belt-and-braces guarantee that the
    /// final path really lives inside the models directory.
    pub fn resolve_model_path(&self, filename: &str) -> Result<PathBuf> {
        validate_model_name(filename)?;

        let base = Path::new(&self.local_models_dir);
        let base_canonical = std::fs::canonicalize(base)
            .map_err(|e| anyhow!("MODELS_DIR '{}' is not accessible: {}", self.local_models_dir, e))?;
        let candidate = base_canonical.join(filename);

        if candidate.exists() {
            let candidate_canonical = std::fs::canonicalize(&candidate)
                .map_err(|e| anyhow!("cannot canonicalize model path for '{}': {}", filename, e))?;
            if !candidate_canonical.starts_with(&base_canonical) {
                return Err(anyhow!(
                    "path traversal blocked: '{}' resolves outside MODELS_DIR",
                    filename
                ));
            }
            return Ok(candidate_canonical);
        }

        if candidate.parent() != Some(base_canonical.as_path()) {
            return Err(anyhow!("path traversal blocked: '{}' escapes MODELS_DIR", filename));
        }
        Ok(candidate)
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
                if validate_model_name(&filename).is_err() {
                    warn!("⚠️ [MinIO Registry] Ignoring unsafe object key '{}'", filename);
                    continue;
                }
                let name = filename.trim_end_matches(".gguf").to_string();
                let is_downloaded = self
                    .resolve_model_path(&filename)
                    .map(|p| p.exists())
                    .unwrap_or(false);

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
            let is_downloaded = self
                .resolve_model_path(filename)
                .map(|p| p.exists())
                .unwrap_or(false);
            MinioModelInfo {
                name,
                filename: filename.to_string(),
                size_bytes: 0,
                is_downloaded,
            }
        }).collect()
    }

    pub async fn ensure_model_downloaded(&self, filename: &str) -> Result<String> {
        validate_model_name(filename)?;
        tokio::fs::create_dir_all(&self.local_models_dir)
            .await
            .map_err(|e| anyhow!("cannot create MODELS_DIR '{}': {}", self.local_models_dir, e))?;
        let local_path = self.resolve_model_path(filename)?;

        if local_path.exists() {
            info!("✅ [MinIO Registry] Model '{}' already present on SSD: {}", filename, local_path.display());
            return Ok(local_path.to_string_lossy().into_owned());
        }

        info!("📥 [MinIO Registry] Model '{}' not on SSD. Streaming download from MinIO...", filename);
        let download_url = format!("{}/{}/{}", self.minio_endpoint, self.bucket, filename);
        let mut response = self.client.get(&download_url).send().await?;
        if !response.status().is_success() {
            return Err(anyhow!("MinIO download failed with HTTP status {}", response.status()));
        }

        let download_result: Result<()> = async {
            let mut dest_file = File::create(&local_path).await?;
            while let Some(chunk) = response.chunk().await? {
                dest_file.write_all(&chunk).await?;
            }
            dest_file.flush().await?;
            Ok(())
        }
        .await;

        if let Err(e) = download_result {
            // Never leave a half-written weights file behind.
            if let Err(cleanup_err) = tokio::fs::remove_file(&local_path).await {
                warn!(
                    "⚠️ [MinIO Registry] Could not remove partial download '{}': {}",
                    local_path.display(),
                    cleanup_err
                );
            }
            return Err(e);
        }

        info!("🎉 [MinIO Registry] Successfully downloaded '{}' to SSD: {}", filename, local_path.display());
        Ok(local_path.to_string_lossy().into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_model_name_accepts_legal_names() {
        assert!(validate_model_name("qwen2.5-coder-3b-instruct-q4_k_m.gguf").is_ok());
        assert!(validate_model_name("DeepSeek-R1-Distill-Qwen-7B-IQ2_M.gguf").is_ok());
        assert!(validate_model_name("a").is_ok());
    }

    #[test]
    fn test_validate_model_name_rejects_traversal_and_unsafe_names() {
        let unsafe_names = [
            "",
            ".",
            "..",
            "../etc/passwd",
            "..%2Fetc%2Fpasswd",
            "a/b.gguf",
            "a\\b.gguf",
            "model.gguf ",
            " model",
            "mod;rm -rf",
            "mod\u{0000}el",
            "$HOME",
        ];
        for name in unsafe_names {
            assert!(
                validate_model_name(name).is_err(),
                "expected rejection for {:?}",
                name
            );
        }
        let overlong = "a".repeat(129);
        assert!(validate_model_name(&overlong).is_err());
    }

    #[test]
    fn test_resolve_model_path_is_confined_to_models_dir() {
        let dir = std::env::temp_dir().join(format!("bgustinfer_minio_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp models dir created");
        let registry = MinioModelRegistry::new(
            "http://127.0.0.1:9000",
            "llm-models",
            dir.to_str().expect("models dir is utf-8"),
        );

        let resolved = registry.resolve_model_path("ok-model.gguf").expect("valid model resolves");
        let base = std::fs::canonicalize(&dir).expect("canonical models dir");
        assert!(resolved.starts_with(&base));

        assert!(registry.resolve_model_path("../escape.gguf").is_err());
        assert!(registry.resolve_model_path("..").is_err());
        assert!(registry.resolve_model_path("a/b.gguf").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
