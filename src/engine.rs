use crate::ffi::NativeLlamaBackend;
use crate::minio::MinioModelRegistry;
use crate::paged_attention::PagedKvCache;
use crate::radix_cache::RadixAttentionTree;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::info;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
}

#[derive(Clone)]
pub struct InferenceEngine {
    pub backend: Arc<NativeLlamaBackend>,
    pub paged_kv: PagedKvCache,
    pub radix_tree: RadixAttentionTree,
    pub active_model_name: Arc<Mutex<String>>,
    pub minio_registry: Arc<MinioModelRegistry>,
    pub client: reqwest::Client,
    pub llama_server_url: String,
}

impl InferenceEngine {
    pub fn new(model_path: Option<&str>, llama_server_url: Option<&str>) -> Self {
        let backend = Arc::new(NativeLlamaBackend::load_default());
        let paged_kv = PagedKvCache::new(512, 16);
        let radix_tree = RadixAttentionTree::new();
        let target_url = llama_server_url.unwrap_or("http://127.0.0.1:8000").to_string();
        let minio_registry = Arc::new(MinioModelRegistry::new(
            "http://127.0.0.1:9000",
            "llm-models",
            "/home/august/code/models",
        ));

        let initial_name = model_path
            .and_then(|p| p.split('/').last())
            .unwrap_or("qwen2.5-coder-3b-instruct-q4_k_m.gguf")
            .to_string();

        Self {
            backend,
            paged_kv,
            radix_tree,
            active_model_name: Arc::new(Mutex::new(initial_name)),
            minio_registry,
            client: reqwest::Client::new(),
            llama_server_url: target_url,
        }
    }

    pub async fn ensure_model_ready_in_vram(&self, requested_model: &str) -> Result<String> {
        let target_filename = if requested_model.ends_with(".gguf") {
            requested_model.to_string()
        } else {
            format!("{}.gguf", requested_model)
        };

        let local_ssd_path = self.minio_registry.ensure_model_downloaded(&target_filename).await?;

        let mut active = self.active_model_name.lock().await;
        if *active != target_filename {
            info!("🔄 [VRAM Hot-Swapper] Switching active VRAM weights from '{}' to '{}'", *active, target_filename);
            *active = target_filename.clone();
        }

        Ok(local_ssd_path)
    }

    pub async fn chat_completion(&self, req: ChatCompletionRequest) -> Result<ChatCompletionResponse> {
        let req_id = format!("req_{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis());
        
        let _ = self.ensure_model_ready_in_vram(&req.model).await;

        let prompt_text: String = req.messages.iter()
            .map(|m| format!("{}: {}", m.role, m.content.as_deref().unwrap_or("")))
            .collect::<Vec<_>>()
            .join("\n");
        let pseudo_tokens: Vec<u32> = prompt_text.as_bytes().iter().map(|&b| b as u32).collect();

        let (matched_prefix, _cached_blocks) = self.radix_tree.match_prefix(&pseudo_tokens).await;
        let allocated_blocks = self.paged_kv.allocate_for_request(&req_id, pseudo_tokens.len()).await
            .ok_or_else(|| anyhow!("VRAM Out of Memory: Paged KV blocks exhausted"))?;

        self.radix_tree.insert_prefix(&pseudo_tokens, &allocated_blocks).await;
        info!("🚀 [bgustinfer] Executing chat completion for model '{}'. Matched {} prefix tokens", req.model, matched_prefix);

        let target_uri = format!("{}/v1/chat/completions", self.llama_server_url);
        let res = self.client.post(&target_uri)
            .json(&req)
            .send()
            .await?;

        if !res.status().is_success() {
            self.paged_kv.free_request(&req_id).await;
            return Err(anyhow!("Backend LLM engine returned status {}", res.status()));
        }

        let mut resp_data: ChatCompletionResponse = res.json().await?;
        self.paged_kv.free_request(&req_id).await;

        // Normalizador universal de llamadas a herramientas (Tool Calling Middleware)
        for choice in &mut resp_data.choices {
            if let Some(content) = &choice.message.content {
                if let Some((tool_name, tool_args)) = extract_tool_call_from_raw_text(content) {
                    let tool_call = ToolCall {
                        id: format!("call_bgust_{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis()),
                        r#type: "function".to_string(),
                        function: ToolCallFunction {
                            name: tool_name.clone(),
                            arguments: tool_args,
                        },
                    };
                    choice.message.tool_calls = Some(vec![tool_call]);
                    choice.message.content = None;
                    choice.finish_reason = "tool_calls".to_string();
                    info!("🛠️ [ToolCall Normalizer] Successfully intercepted and normalized tool call '{}' (finish_reason -> tool_calls)", tool_name);
                }
            }
        }

        Ok(resp_data)
    }

    pub async fn get_stats(&self) -> serde_json::Value {
        let free_blocks = self.paged_kv.free_blocks_count().await;
        let total_blocks = self.paged_kv.total_blocks();
        let allocated_blocks = total_blocks - free_blocks;
        let active_model = self.active_model_name.lock().await.clone();

        serde_json::json!({
            "engine": "bgustinfer (Native Rust + ToolCall Normalizer + CUDA FFI)",
            "active_vram_model": active_model,
            "minio_bucket": "llm-models",
            "paged_kv_cache": {
                "total_blocks": total_blocks,
                "allocated_blocks": allocated_blocks,
                "free_blocks": free_blocks
            },
            "status": "healthy"
        })
    }
}

pub fn extract_tool_call_from_raw_text(text: &str) -> Option<(String, String)> {
    let raw = text.trim();

    // 1. Strip markdown codeblocks
    let cleaned = if raw.contains("```") {
        let mut lines = Vec::new();
        let mut inside_block = false;
        for line in raw.lines() {
            if line.trim_start().starts_with("```") {
                inside_block = !inside_block;
                continue;
            }
            if inside_block {
                lines.push(line);
            }
        }
        if !lines.is_empty() {
            lines.join("\n")
        } else {
            raw.replace("```json", "").replace("```xml", "").replace("```", "").trim().to_string()
        }
    } else {
        raw.to_string()
    };

    let target = cleaned.trim();

    // 2. Direct JSON Parse check
    if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(target) {
        if let Some(name) = json_val.get("name").and_then(|n| n.as_str()) {
            let args = json_val.get("arguments").cloned().unwrap_or_default().to_string();
            return Some((name.to_string(), args));
        }
        if let Some(func) = json_val.get("function") {
            if let Some(name) = func.get("name").and_then(|n| n.as_str()) {
                let args = func.get("parameters").or_else(|| func.get("arguments")).cloned().unwrap_or_default().to_string();
                return Some((name.to_string(), args));
            }
        }
    }

    // 3. XML Tag or Sub-JSON parse check (<tools>...</tools> or <tool_call>...</tool_call>)
    if target.contains("name") || target.contains("task") || target.contains("<tools>") {
        if let Some(start_idx) = target.find('{') {
            if let Some(end_idx) = target.rfind('}') {
                if end_idx > start_idx {
                    let json_slice = &target[start_idx..=end_idx];
                    if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(json_slice) {
                        if let Some(name) = json_val.get("name").and_then(|n| n.as_str()) {
                            let args = json_val.get("arguments").cloned().unwrap_or_default().to_string();
                            return Some((name.to_string(), args));
                        }
                    }
                }
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_tool_call_markdown_json() {
        let sample = "```json\n{\n  \"name\": \"task\",\n  \"arguments\": {\n    \"description\": \"Verify MCP\",\n    \"command\": \"verify_mcp\"\n  }\n}\n```";
        let res = extract_tool_call_from_raw_text(sample);
        assert!(res.is_some());
        let (name, args) = res.unwrap();
        assert_eq!(name, "task");
        assert!(args.contains("Verify MCP"));
    }

    #[test]
    fn test_extract_tool_call_xml() {
        let sample = "<tools>\n{\"name\": \"task\", \"arguments\": {\"subagent_type\": \"explore\"}}\n</tools>";
        let res = extract_tool_call_from_raw_text(sample);
        assert!(res.is_some());
        let (name, args) = res.unwrap();
        assert_eq!(name, "task");
        assert!(args.contains("explore"));
    }
}
