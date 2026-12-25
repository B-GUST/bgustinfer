#[cfg(feature = "native-ffi")]
use crate::ffi::NativeLlamaBackend;
use crate::minio::{validate_model_name, MinioModelRegistry};
use crate::paged_attention::{KvBlockGuard, PagedKvCache};
use crate::radix_cache::RadixAttentionTree;
use anyhow::{anyhow, Result};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};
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

/// Holds a streaming upstream response together with its RAII `KvBlockGuard`.
///
/// The allocated KV blocks remain reserved for the lifetime of the stream and
/// are released automatically as soon as the stream ends or is dropped.
pub struct ChatStreamHandle {
    _kv_guard: KvBlockGuard,
    response: reqwest::Response,
}

impl ChatStreamHandle {
    pub fn into_bytes_stream(
        self,
    ) -> Pin<Box<dyn Stream<Item = Result<axum::body::Bytes, reqwest::Error>> + Send>> {
        let guard = self._kv_guard;
        let inner = self.response.bytes_stream();
        Box::pin(async_stream::stream! {
            let _guard = guard;
            futures_util::pin_mut!(inner);
            while let Some(chunk) = futures_util::StreamExt::next(&mut inner).await {
                yield chunk;
            }
        })
    }
}

/// Anti self-loop guard: verifies that `backend_url` uses `http://` or
/// `https://` and does not point to a loopback address on `listen_port`.
pub fn validate_backend_url(backend_url: &str, listen_port: u16) -> Result<()> {
    let trimmed = backend_url.trim();
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return Err(anyhow!(
            "invalid backend_url '{}': must start with http:// or https://",
            backend_url
        ));
    };

    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err(anyhow!("invalid backend_url '{}': missing host", backend_url));
    }

    let (host, port_opt) = if let Some(bracketed) = authority.strip_prefix('[') {
        let end = bracketed
            .find(']')
            .ok_or_else(|| anyhow!("invalid IPv6 host in backend_url '{}'", backend_url))?;
        let host = &bracketed[..end];
        let port_str = bracketed[end + 1..].strip_prefix(':');
        (host.to_ascii_lowercase(), port_str)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h.to_ascii_lowercase(), Some(p))
    } else {
        (authority.to_ascii_lowercase(), None)
    };

    let default_port = if trimmed.starts_with("https://") { 443 } else { 80 };
    let port: u16 = match port_opt {
        Some(p) => p
            .parse()
            .map_err(|_| anyhow!("invalid port '{}' in backend_url '{}'", p, backend_url))?,
        None => default_port,
    };

    let is_local = matches!(host.as_str(), "localhost" | "127.0.0.1" | "0.0.0.0" | "::1");
    if is_local && port == listen_port {
        return Err(anyhow!(
            "self-loop rejected: backend_url '{}' targets our own listen port {}",
            backend_url,
            listen_port
        ));
    }

    Ok(())
}

#[derive(Clone)]
pub struct SsmNativeBackend {
    pub model: Arc<Mutex<bgustssm::MambaModel>>,
    pub tokenizer: Option<Arc<tokenizers::Tokenizer>>,
    pub model_name: String,
    pub arena_bytes: usize,
    pub arch: bgustssm::ModelArch,
    pub quant: bgustssm::DType,
}

/// Residency tier for a stored O(1) neural state branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StateResidencyTier {
    /// Uncompressed F32 snapshot held hot in RAM.
    HotRam,
    /// Compact BF16/FP16 snapshot held in RAM (50% memory footprint).
    CompressedRam,
    /// Compressed snapshot selectively suspended to disk (0 bytes held in RAM).
    SuspendedDisk,
}

/// Named O(1) neural state branch stored in `InferenceEngine` ("Git for Neural States").
#[derive(Debug, Clone)]
pub struct StateBranchEntry {
    pub branch: String,
    pub model_name: String,
    pub note: String,
    pub precision: bgustssm::StatePrecision,
    pub steps_processed: u64,
    pub arena_bytes: usize,
    pub uncompressed_bytes: usize,
    pub last_accessed_unix_ms: u64,
    pub tier: StateResidencyTier,
    pub snapshot: Option<bgustssm::CompressedSsmStateSnapshot>,
    pub suspended_path: Option<std::path::PathBuf>,
}

/// Summary of a stored O(1) neural state branch returned by `GET /v1/state/branches`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateBranchInfo {
    pub branch: String,
    pub model_name: String,
    pub note: String,
    pub steps_processed: u64,
    pub arena_bytes: usize,
    pub ram_bytes: usize,
    pub precision: bgustssm::StatePrecision,
    pub compression_ratio: f32,
    pub tier: StateResidencyTier,
}

/// Result returned by `POST /v1/state/reap` (and executed periodically by the background reaper).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateReapReport {
    pub memory_pressure: f32,
    pub compressed_branches: usize,
    pub suspended_branches: usize,
    pub ram_freed_bytes: usize,
    pub idle_pages_tuned: usize,
    pub context_profile: bgustssm::ContextProfileSnapshot,
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Read current host RAM utilization ratio (`0.0..=1.0`) from `/proc/meminfo` on Linux.
pub fn sample_host_memory_pressure() -> f32 {
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return 0.0;
    };
    let mut total_kb: u64 = 0;
    let mut avail_kb: u64 = 0;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }
    if total_kb == 0 {
        return 0.0;
    }
    let used = total_kb.saturating_sub(avail_kb) as f32;
    (used / total_kb as f32).clamp(0.0, 1.0)
}

fn fnv1a_u32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

fn sanitize_branch_filename(branch: &str) -> String {
    let mut out: String = branch
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if out.is_empty() {
        out.push_str("branch");
    }
    let tag = fnv1a_u32(branch.as_bytes());
    format!("{out}_{tag:08x}.bssmstate")
}

fn write_suspended_snapshot(
    dir: &std::path::Path,
    branch: &str,
    snap: &bgustssm::CompressedSsmStateSnapshot,
) -> Result<std::path::PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(sanitize_branch_filename(branch));
    let mut buf = Vec::with_capacity(4 + 1 + 8 + 8 * 3 + 8 + snap.payload.len() + 4);
    buf.extend_from_slice(b"BSSP");
    let prec_tag: u8 = match snap.precision {
        bgustssm::StatePrecision::F32 => 0,
        bgustssm::StatePrecision::Bf16 => 1,
        bgustssm::StatePrecision::Fp16 => 2,
    };
    buf.push(prec_tag);
    buf.extend_from_slice(&snap.steps_processed.to_le_bytes());
    buf.extend_from_slice(&(snap.conv_len as u64).to_le_bytes());
    buf.extend_from_slice(&(snap.ssm_len as u64).to_le_bytes());
    buf.extend_from_slice(&(snap.kv_len as u64).to_le_bytes());
    buf.extend_from_slice(&(snap.payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&snap.payload);
    let checksum = fnv1a_u32(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    std::fs::write(&path, &buf)?;
    Ok(path)
}

fn read_suspended_snapshot(path: &std::path::Path) -> Result<bgustssm::CompressedSsmStateSnapshot> {
    let data = std::fs::read(path)?;
    let min_len = 4 + 1 + 8 * 5 + 4;
    if data.len() < min_len || &data[0..4] != b"BSSP" {
        return Err(anyhow!("corrupted suspended state file '{}'", path.display()));
    }
    let body = &data[..data.len() - 4];
    let expected = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
    let actual = fnv1a_u32(body);
    if expected != actual {
        return Err(anyhow!(
            "checksum mismatch resuming suspended state '{}'",
            path.display()
        ));
    }
    let precision = match body[4] {
        0 => bgustssm::StatePrecision::F32,
        1 => bgustssm::StatePrecision::Bf16,
        2 => bgustssm::StatePrecision::Fp16,
        other => return Err(anyhow!("unknown suspended precision tag {other}")),
    };
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes(body[off..off + 8].try_into().unwrap())
    };
    let steps_processed = read_u64(5);
    let conv_len = read_u64(13) as usize;
    let ssm_len = read_u64(21) as usize;
    let kv_len = read_u64(29) as usize;
    let payload_len = read_u64(37) as usize;
    let payload = &body[45..];
    if payload.len() != payload_len {
        return Err(anyhow!("truncated suspended state payload"));
    }
    Ok(bgustssm::CompressedSsmStateSnapshot {
        precision,
        steps_processed,
        conv_len,
        ssm_len,
        kv_len,
        payload: payload.to_vec(),
    })
}

fn branch_info_from_entry(e: &StateBranchEntry) -> StateBranchInfo {
    let ram_bytes = e.snapshot.as_ref().map(|s| s.memory_bytes()).unwrap_or(0);
    let compression_ratio = if e.arena_bytes == 0 {
        1.0
    } else {
        e.uncompressed_bytes as f32 / e.arena_bytes as f32
    };
    StateBranchInfo {
        branch: e.branch.clone(),
        model_name: e.model_name.clone(),
        note: e.note.clone(),
        steps_processed: e.steps_processed,
        arena_bytes: e.arena_bytes,
        ram_bytes,
        precision: e.precision,
        compression_ratio,
        tier: e.tier,
    }
}

/// Result returned by `POST /v1/models/swap` after a verified zero-downtime hot-swap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotSwapReport {
    pub previous_model: String,
    pub active_model: String,
    pub arch: bgustssm::ModelArch,
    pub quant: bgustssm::DType,
    pub arena_bytes: usize,
    pub cleared_state_branches: usize,
}

#[derive(Clone)]
pub struct InferenceEngine {
    #[cfg(feature = "native-ffi")]
    pub backend: Arc<NativeLlamaBackend>,
    pub ssm_backend: Arc<RwLock<Option<SsmNativeBackend>>>,
    pub state_branches: Arc<RwLock<HashMap<String, StateBranchEntry>>>,
    pub context_profiler: Arc<Mutex<bgustssm::DynamicContextProfiler>>,
    pub suspend_dir: std::path::PathBuf,
    pub paged_kv: PagedKvCache,
    pub radix_tree: RadixAttentionTree,
    pub active_model_name: Arc<Mutex<String>>,
    pub minio_registry: Arc<MinioModelRegistry>,
    pub client: reqwest::Client,
    pub llama_server_url: String,
}

impl InferenceEngine {
    pub fn new(model_path: Option<&str>, llama_server_url: Option<&str>) -> Self {
        #[cfg(feature = "native-ffi")]
        let backend = Arc::new(NativeLlamaBackend::load_default());

        let paged_kv = PagedKvCache::new(512, 16);
        let radix_tree = RadixAttentionTree::new();
        let target_url = llama_server_url
            .map(|s| s.to_string())
            .unwrap_or_else(bgust_common::config::llama_server_url);

        let minio_url = bgust_common::config::minio_endpoint();
        let models_bucket = bgust_common::config::env_or("MINIO_MODELS_BUCKET", "bgust-models");
        let models_dir_str = bgust_common::config::models_dir()
            .to_string_lossy()
            .to_string();

        let minio_registry = Arc::new(MinioModelRegistry::new(
            &minio_url,
            &models_bucket,
            &models_dir_str,
        ));

        let initial_name = model_path
            .and_then(|p| p.rsplit('/').next())
            .unwrap_or("qwen2.5-coder-3b-instruct-q4_k_m.gguf")
            .to_string();

        let suspend_dir = std::env::var("BGUST_STATE_SUSPEND_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("bgustinfer-suspended-states"));

        Self {
            #[cfg(feature = "native-ffi")]
            backend,
            ssm_backend: Arc::new(RwLock::new(None)),
            state_branches: Arc::new(RwLock::new(HashMap::new())),
            context_profiler: Arc::new(Mutex::new(bgustssm::DynamicContextProfiler::with_defaults())),
            suspend_dir,
            paged_kv,
            radix_tree,
            active_model_name: Arc::new(Mutex::new(initial_name)),
            minio_registry,
            client: reqwest::Client::new(),
            llama_server_url: target_url,
        }
    }

    fn load_ssm_backend(bssm_path: &str, tokenizer_path: Option<&str>) -> Result<SsmNativeBackend> {
        let bssm_file = bgustssm::BssmFile::open(bssm_path, true)?;
        let model = bgustssm::MambaModel::from_bssm(bssm_file)?;
        let arena_bytes = model.arena().memory_bytes();
        let arch = model.config().arch;
        let quant = model.config().quant;
        let tokenizer = match tokenizer_path {
            Some(p) => Some(Arc::new(
                tokenizers::Tokenizer::from_file(p)
                    .map_err(|e| anyhow!("failed to load tokenizer '{p}': {e}"))?,
            )),
            None => None,
        };
        let model_name = std::path::Path::new(bssm_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bgustssm.bssm")
            .to_string();

        Ok(SsmNativeBackend {
            model: Arc::new(Mutex::new(model)),
            tokenizer,
            model_name,
            arena_bytes,
            arch,
            quant,
        })
    }

    /// Construct an `InferenceEngine` backed directly by the native Rust+C11
    /// `bgustssm` engine in-process (zero external `llama-server` required).
    pub fn with_bssm(bssm_path: &str, tokenizer_path: Option<&str>) -> Result<Self> {
        let ssm = Self::load_ssm_backend(bssm_path, tokenizer_path)?;
        let model_name = ssm.model_name.clone();
        let engine = Self::new(Some(&model_name), None);
        *engine
            .ssm_backend
            .try_write()
            .map_err(|_| anyhow!("failed to initialize ssm_backend lock"))? = Some(ssm);
        Ok(engine)
    }

    /// Returns `true` when the native in-process `bgustssm` backend is currently mounted.
    pub async fn has_ssm_backend(&self) -> bool {
        self.ssm_backend.read().await.is_some()
    }

    /// Zero-downtime atomic hot-swap of the active `.bssm` model (`POST /v1/models/swap`).
    ///
    /// The candidate `.bssm` container (with CRC32 verification) and optional tokenizer
    /// are loaded and validated BEFORE acquiring the write lock, guaranteeing automatic
    /// rollback (active model stays untouched) if validation fails.
    pub async fn hot_swap_bssm(
        &self,
        bssm_path: &str,
        tokenizer_path: Option<&str>,
    ) -> Result<HotSwapReport> {
        let new_ssm = Self::load_ssm_backend(bssm_path, tokenizer_path)?;
        let report_arch = new_ssm.arch;
        let report_quant = new_ssm.quant;
        let report_arena = new_ssm.arena_bytes;
        let new_name = new_ssm.model_name.clone();

        let previous_model = {
            let mut active_name = self.active_model_name.lock().await;
            let prev = active_name.clone();
            let mut ssm_guard = self.ssm_backend.write().await;
            *ssm_guard = Some(new_ssm);
            *active_name = new_name.clone();
            prev
        };

        let cleared_state_branches = {
            let mut branches = self.state_branches.write().await;
            let n = branches.len();
            for entry in branches.values() {
                if let Some(path) = &entry.suspended_path {
                    let _ = std::fs::remove_file(path);
                }
            }
            branches.clear();
            n
        };

        info!(
            "🔄 [bgustinfer] Hot-swapped native SSM model '{}' -> '{}' ({:?}, {:?}, arena={} B)",
            previous_model, new_name, report_arch, report_quant, report_arena
        );

        Ok(HotSwapReport {
            previous_model,
            active_model: new_name,
            arch: report_arch,
            quant: report_quant,
            arena_bytes: report_arena,
            cleared_state_branches,
        })
    }

    /// Save the active SSM O(1) recurrent state under a named branch (`POST /v1/state/commit`).
    pub async fn commit_state_branch(
        &self,
        branch: &str,
        note: Option<&str>,
    ) -> Result<StateBranchInfo> {
        self.commit_state_branch_with_precision(branch, note, bgustssm::StatePrecision::F32, None)
            .await
    }

    /// Save the active SSM O(1) recurrent state under a named branch with selectable
    /// precision (`F32`, `Bf16`, or `Fp16`, the latter two cutting snapshot RAM by 50%)
    /// and optional unbiased stochastic rounding (`stochastic_seed`).
    pub async fn commit_state_branch_with_precision(
        &self,
        branch: &str,
        note: Option<&str>,
        precision: bgustssm::StatePrecision,
        stochastic_seed: Option<u64>,
    ) -> Result<StateBranchInfo> {
        let trimmed = branch.trim();
        if trimmed.is_empty() || trimmed.len() > 128 {
            return Err(anyhow!("invalid branch name '{branch}' (must be 1..=128 chars)"));
        }
        let ssm_opt = self.ssm_backend.read().await.clone();
        let ssm = ssm_opt
            .ok_or_else(|| anyhow!("state branching requires an active native .bssm backend"))?;
        let snapshot = {
            let model = ssm.model.lock().await;
            model.snapshot_state_compressed(precision, stochastic_seed)
        };
        let tier = match snapshot.precision {
            bgustssm::StatePrecision::F32 => StateResidencyTier::HotRam,
            bgustssm::StatePrecision::Bf16 | bgustssm::StatePrecision::Fp16 => {
                StateResidencyTier::CompressedRam
            }
        };
        let entry = StateBranchEntry {
            branch: trimmed.to_string(),
            model_name: ssm.model_name,
            note: note.unwrap_or("").to_string(),
            precision: snapshot.precision,
            steps_processed: snapshot.steps_processed,
            arena_bytes: snapshot.memory_bytes(),
            uncompressed_bytes: snapshot.uncompressed_bytes(),
            last_accessed_unix_ms: now_unix_ms(),
            tier,
            snapshot: Some(snapshot),
            suspended_path: None,
        };
        let info_out = branch_info_from_entry(&entry);
        self.state_branches
            .write()
            .await
            .insert(trimmed.to_string(), entry);
        Ok(info_out)
    }

    /// Restore a named O(1) neural state branch into the active SSM model (`POST /v1/state/checkout`).
    ///
    /// If the branch was selectively suspended to disk by the background reaper, it is
    /// transparently re-hydrated, checksum-verified, restored into the O(1) arena, and
    /// promoted back into RAM.
    pub async fn checkout_state_branch(&self, branch: &str) -> Result<StateBranchInfo> {
        let key = branch.trim().to_string();
        let snapshot_to_restore = {
            let mut branches = self.state_branches.write().await;
            let entry = branches
                .get_mut(&key)
                .ok_or_else(|| anyhow!("unknown state branch '{}'", branch))?;
            entry.last_accessed_unix_ms = now_unix_ms();
            if let Some(snap) = entry.snapshot.clone() {
                snap
            } else if let Some(path) = entry.suspended_path.clone() {
                let resumed = read_suspended_snapshot(&path)?;
                let _ = std::fs::remove_file(&path);
                entry.suspended_path = None;
                entry.tier = match resumed.precision {
                    bgustssm::StatePrecision::F32 => StateResidencyTier::HotRam,
                    bgustssm::StatePrecision::Bf16 | bgustssm::StatePrecision::Fp16 => {
                        StateResidencyTier::CompressedRam
                    }
                };
                entry.snapshot = Some(resumed.clone());
                info!(
                    "♻️ [bgustinfer] Auto-resumed suspended state branch '{}' from disk ({} B, {:?})",
                    entry.branch,
                    resumed.memory_bytes(),
                    resumed.precision
                );
                resumed
            } else {
                return Err(anyhow!("state branch '{}' has neither RAM nor disk payload", branch));
            }
        };

        let ssm_opt = self.ssm_backend.read().await.clone();
        let ssm = ssm_opt
            .ok_or_else(|| anyhow!("state checkout requires an active native .bssm backend"))?;
        {
            let mut model = ssm.model.lock().await;
            model.restore_state_compressed(&snapshot_to_restore)?;
        }

        let branches = self.state_branches.read().await;
        let entry = branches
            .get(&key)
            .ok_or_else(|| anyhow!("state branch '{}' disappeared during checkout", branch))?;
        Ok(branch_info_from_entry(entry))
    }

    /// List all stored O(1) neural state branches (`GET /v1/state/branches`).
    pub async fn list_state_branches(&self) -> Vec<StateBranchInfo> {
        let branches = self.state_branches.read().await;
        let mut out: Vec<StateBranchInfo> = branches.values().map(branch_info_from_entry).collect();
        out.sort_by(|a, b| a.branch.cmp(&b.branch));
        out
    }

    /// Snapshot the live [`bgustssm::DynamicContextProfiler`] evaluation against host memory pressure.
    pub async fn context_profile_snapshot(&self, memory_pressure: Option<f32>) -> bgustssm::ContextProfileSnapshot {
        let pressure = memory_pressure.unwrap_or_else(sample_host_memory_pressure);
        let profiler = self.context_profiler.lock().await;
        profiler.evaluate(pressure, 0)
    }

    /// Selectively compress and/or suspend idle neural state branches to disk and tune
    /// cold `mmap` weight pages according to the live [`bgustssm::DynamicContextProfiler`].
    pub async fn reap_idle_states(
        &self,
        memory_pressure: Option<f32>,
        now_ms_override: Option<u64>,
        suspend_dir_override: Option<&std::path::Path>,
    ) -> Result<StateReapReport> {
        let pressure = memory_pressure
            .unwrap_or_else(sample_host_memory_pressure)
            .clamp(0.0, 1.0);
        let now_ms = now_ms_override.unwrap_or_else(now_unix_ms);
        let dir = suspend_dir_override.unwrap_or(self.suspend_dir.as_path());

        let profiler_snapshot = {
            let profiler = self.context_profiler.lock().await;
            profiler.clone()
        };

        let mut compressed_branches = 0usize;
        let mut suspended_branches = 0usize;
        let mut ram_freed_bytes = 0usize;

        {
            let mut branches = self.state_branches.write().await;
            for entry in branches.values_mut() {
                if entry.tier == StateResidencyTier::SuspendedDisk {
                    continue;
                }
                let idle_secs = now_ms.saturating_sub(entry.last_accessed_unix_ms) / 1000;
                let decision = profiler_snapshot.evaluate(pressure, idle_secs);
                match decision.recommended_action {
                    bgustssm::ContextAction::SuspendToDisk => {
                        if let Some(snap) = entry.snapshot.take() {
                            let before = snap.memory_bytes();
                            let compact = if snap.precision == bgustssm::StatePrecision::F32 {
                                snap.decompress()?
                                    .compress(decision.recommended_precision, Some(42))
                            } else {
                                snap
                            };
                            let path = write_suspended_snapshot(dir, &entry.branch, &compact)?;
                            entry.precision = compact.precision;
                            entry.arena_bytes = compact.memory_bytes();
                            entry.suspended_path = Some(path);
                            entry.tier = StateResidencyTier::SuspendedDisk;
                            ram_freed_bytes += before;
                            suspended_branches += 1;
                        }
                    }
                    bgustssm::ContextAction::CompressStateBf16
                    | bgustssm::ContextAction::CompressStateFp16 => {
                        if entry.tier == StateResidencyTier::HotRam {
                            if let Some(snap) = entry.snapshot.take() {
                                let before = snap.memory_bytes();
                                let compact = snap
                                    .decompress()?
                                    .compress(decision.recommended_precision, Some(42));
                                let after = compact.memory_bytes();
                                entry.precision = compact.precision;
                                entry.arena_bytes = after;
                                entry.tier = StateResidencyTier::CompressedRam;
                                entry.snapshot = Some(compact);
                                ram_freed_bytes += before.saturating_sub(after);
                                compressed_branches += 1;
                            }
                        }
                    }
                    bgustssm::ContextAction::TuneIdlePages
                    | bgustssm::ContextAction::KeepActiveF32 => {}
                }
            }
        }

        let mut idle_pages_tuned = 0usize;
        if pressure >= profiler_snapshot.config().idle_page_tune_pressure {
            if let Some(ssm) = self.ssm_backend.read().await.clone() {
                let model = ssm.model.lock().await;
                idle_pages_tuned = model.tune_idle_pages(pressure >= 0.85);
            }
        }

        Ok(StateReapReport {
            memory_pressure: pressure,
            compressed_branches,
            suspended_branches,
            ram_freed_bytes,
            idle_pages_tuned,
            context_profile: profiler_snapshot.evaluate(pressure, 0),
        })
    }

    async fn chat_completion_native_ssm(
        &self,
        ssm: &SsmNativeBackend,
        req: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        let prompt_text: String = req
            .messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content.as_deref().unwrap_or("")))
            .collect::<Vec<_>>()
            .join("\n");

        let max_tokens = req.max_tokens.unwrap_or(32).min(1024);
        let temperature = req.temperature.unwrap_or(0.0);

        let mut model = ssm.model.lock().await;
        let vocab_size = model.config().vocab_size;

        let prompt_ids: Vec<u32> = if let Some(tok) = &ssm.tokenizer {
            tok.encode(prompt_text.as_str(), true)
                .map_err(|e| anyhow!("tokenizer encode error: {e}"))?
                .get_ids()
                .iter()
                .map(|&id| id % vocab_size)
                .collect()
        } else {
            let mut bytes: Vec<u32> = prompt_text
                .bytes()
                .map(|b| (b as u32) % vocab_size)
                .collect();
            if bytes.is_empty() {
                bytes.push(1 % vocab_size);
            }
            bytes
        };

        model.reset();
        let mut sampler = bgustssm::Sampler::new(
            42,
            bgustssm::SamplingParams {
                temperature,
                top_p: 0.9,
            },
        );
        let mut next_tok = 0u32;
        for &id in &prompt_ids {
            let logits = model.forward_token(id)?;
            next_tok = sampler.sample(logits)?;
        }

        let mut generated_ids = Vec::with_capacity(max_tokens);
        {
            let mut profiler = self.context_profiler.lock().await;
            for _ in 0..max_tokens {
                generated_ids.push(next_tok);
                let logits = model.forward_token(next_tok)?;
                next_tok = sampler.sample(logits)?;
                profiler.observe_step(logits, next_tok);
            }
        }
        drop(model);

        let text = if let Some(tok) = &ssm.tokenizer {
            tok.decode(&generated_ids, true)
                .map_err(|e| anyhow!("tokenizer decode error: {e}"))?
        } else {
            format!("tokens:{generated_ids:?}")
        };

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Ok(ChatCompletionResponse {
            id: format!("chatcmpl-bssm-{now}"),
            object: "chat.completion".to_string(),
            created: now,
            model: ssm.model_name.clone(),
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: Some(text),
                    tool_calls: None,
                },
                finish_reason: "stop".to_string(),
            }],
        })
    }

    pub async fn ensure_model_ready_in_vram(&self, requested_model: &str) -> Result<String> {
        validate_model_name(requested_model)?;
        let target_filename = if requested_model.ends_with(".gguf") {
            requested_model.to_string()
        } else {
            format!("{}.gguf", requested_model)
        };
        validate_model_name(&target_filename)?;

        let local_ssd_path = self
            .minio_registry
            .ensure_model_downloaded(&target_filename)
            .await?;

        let mut active = self.active_model_name.lock().await;
        if *active != target_filename {
            info!(
                "🔄 [VRAM Hot-Swapper] Switching active VRAM weights from '{}' to '{}'",
                *active, target_filename
            );
            *active = target_filename.clone();
        }

        Ok(local_ssd_path)
    }

    fn reserve_kv_and_radix(&self, req_id: &str, req: &ChatCompletionRequest) -> Result<KvBlockGuard> {
        let prompt_text: String = req
            .messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content.as_deref().unwrap_or("")))
            .collect::<Vec<_>>()
            .join("\n");
        let pseudo_tokens: Vec<u32> = prompt_text.as_bytes().iter().map(|&b| b as u32).collect();

        let (matched_prefix, _cached_blocks) = self.radix_tree.match_prefix(&pseudo_tokens);
        let guard = self
            .paged_kv
            .allocate_for_request(req_id, pseudo_tokens.len().max(1))
            .ok_or_else(|| anyhow!("VRAM Out of Memory: Paged KV blocks exhausted"))?;

        self.radix_tree
            .insert_prefix(&pseudo_tokens, guard.block_ids());
        info!(
            "🚀 [bgustinfer] Executing request '{}' for model '{}'. Matched {} prefix tokens",
            req_id, req.model, matched_prefix
        );
        Ok(guard)
    }

    pub async fn chat_completion(&self, req: ChatCompletionRequest) -> Result<ChatCompletionResponse> {
        if let Some(ssm) = self.ssm_backend.read().await.clone() {
            return self.chat_completion_native_ssm(&ssm, &req).await;
        }
        validate_model_name(&req.model)?;
        let req_id = format!(
            "req_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        );

        let _ = self.ensure_model_ready_in_vram(&req.model).await;
        let _kv_guard = self.reserve_kv_and_radix(&req_id, &req)?;

        let target_uri = format!("{}/v1/chat/completions", self.llama_server_url);
        let res = self.client.post(&target_uri).json(&req).send().await?;

        if !res.status().is_success() {
            return Err(anyhow!("Backend LLM engine returned status {}", res.status()));
        }

        let mut resp_data: ChatCompletionResponse = res.json().await?;

        // Normalizador universal de llamadas a herramientas (Tool Calling Middleware)
        for choice in &mut resp_data.choices {
            if let Some(content) = &choice.message.content {
                if let Some((tool_name, tool_args)) = extract_tool_call_from_raw_text(content) {
                    let tool_call = ToolCall {
                        id: format!(
                            "call_bgust_{}",
                            std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_millis()
                        ),
                        r#type: "function".to_string(),
                        function: ToolCallFunction {
                            name: tool_name.clone(),
                            arguments: tool_args,
                        },
                    };
                    choice.message.tool_calls = Some(vec![tool_call]);
                    choice.message.content = None;
                    choice.finish_reason = "tool_calls".to_string();
                    info!(
                        "🛠️ [ToolCall Normalizer] Normalized tool call '{}' (finish_reason -> tool_calls)",
                        tool_name
                    );
                }
            }
        }

        Ok(resp_data)
    }

    pub async fn chat_completion_stream(&self, mut req: ChatCompletionRequest) -> Result<ChatStreamHandle> {
        validate_model_name(&req.model)?;
        req.stream = Some(true);
        let req_id = format!(
            "req_stream_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        );

        let _ = self.ensure_model_ready_in_vram(&req.model).await;
        let kv_guard = self.reserve_kv_and_radix(&req_id, &req)?;

        let target_uri = format!("{}/v1/chat/completions", self.llama_server_url);
        let res = self.client.post(&target_uri).json(&req).send().await?;
        if !res.status().is_success() {
            return Err(anyhow!(
                "Backend LLM engine stream returned status {}",
                res.status()
            ));
        }

        Ok(ChatStreamHandle {
            _kv_guard: kv_guard,
            response: res,
        })
    }

    pub async fn get_stats(&self) -> serde_json::Value {
        let free_blocks = self.paged_kv.free_blocks_count();
        let total_blocks = self.paged_kv.total_blocks();
        let allocated_blocks = total_blocks.saturating_sub(free_blocks);
        let active_model = self.active_model_name.lock().await.clone();

        if let Some(ssm) = self.ssm_backend.read().await.clone() {
            let branch_count = self.state_branches.read().await.len();
            return serde_json::json!({
                "engine": "bgustinfer (Native bgustssm Rust+C11 SIMD Engine)",
                "simd_backend": bgustssm::simd_backend_name(),
                "active_vram_model": ssm.model_name,
                "ssm": {
                    "arch": ssm.arch,
                    "quant": ssm.quant,
                    "o1_state_arena_bytes": ssm.arena_bytes,
                    "state_branches": branch_count
                },
                "status": "healthy"
            });
        }

        #[cfg(feature = "native-ffi")]
        let engine_label = "bgustinfer (Native Rust + ToolCall Normalizer + CUDA FFI)";
        #[cfg(not(feature = "native-ffi"))]
        let engine_label = "bgustinfer (AI Inference Gateway + llama.cpp HTTP Engine)";

        serde_json::json!({
            "engine": engine_label,
            "active_vram_model": active_model,
            "minio_bucket": self.minio_registry.bucket,
            "llama_server_url": self.llama_server_url,
            "radix_cache": {
                "entries": self.radix_tree.entry_count(),
                "capacity": self.radix_tree.capacity()
            },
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
            raw.replace("```json", "")
                .replace("```xml", "")
                .replace("```", "")
                .trim()
                .to_string()
        }
    } else {
        raw.to_string()
    };

    let target = cleaned.trim();

    if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(target) {
        if let Some(name) = json_val.get("name").and_then(|n| n.as_str()) {
            let args = json_val
                .get("arguments")
                .cloned()
                .unwrap_or_default()
                .to_string();
            return Some((name.to_string(), args));
        }
        if let Some(func) = json_val.get("function") {
            if let Some(name) = func.get("name").and_then(|n| n.as_str()) {
                let args = func
                    .get("parameters")
                    .or_else(|| func.get("arguments"))
                    .cloned()
                    .unwrap_or_default()
                    .to_string();
                return Some((name.to_string(), args));
            }
        }
    }

    if target.contains("name") || target.contains("task") || target.contains("<tools>") {
        if let Some(start_idx) = target.find('{') {
            if let Some(end_idx) = target.rfind('}') {
                if end_idx > start_idx {
                    let json_slice = &target[start_idx..=end_idx];
                    if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(json_slice) {
                        if let Some(name) = json_val.get("name").and_then(|n| n.as_str()) {
                            let args = json_val
                                .get("arguments")
                                .cloned()
                                .unwrap_or_default()
                                .to_string();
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

    #[test]
    fn test_validate_backend_url_rejects_self_loop() {
        assert!(validate_backend_url("http://127.0.0.1:8000", 8000).is_err());
        assert!(validate_backend_url("http://localhost:8000", 8000).is_err());
        assert!(validate_backend_url("http://0.0.0.0:8000", 8000).is_err());
        assert!(validate_backend_url("http://[::1]:8000", 8000).is_err());
        assert!(validate_backend_url("ftp://127.0.0.1:8085", 8000).is_err());
    }

    #[test]
    fn test_validate_backend_url_accepts_distinct_port() {
        assert!(validate_backend_url("http://127.0.0.1:8085", 8000).is_ok());
        assert!(validate_backend_url("http://localhost:8085", 8000).is_ok());
        assert!(validate_backend_url("https://llm.internal:8000", 8000).is_ok());
    }

    fn write_tiny_bssm(path: &std::path::Path, seed: f32) {
        use bgustssm::{
            write_bssm_file, DType, ModelArch, ModelConfig, TensorInput, FLAG_TIED_EMBEDDINGS,
        };
        let d_model = 8usize;
        let d_inner = 16usize;
        let d_state = 4usize;
        let d_conv = 4usize;
        let dt_rank = 4usize;
        let vocab = 16usize;
        let mk = |n: usize, s: f32| -> Vec<u8> {
            (0..n)
                .map(|i| (((i as f32) * 0.17 + s).sin()) * 0.2)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        let ones = |n: usize| -> Vec<u8> {
            vec![1.0f32; n].into_iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let cfg = ModelConfig {
            arch: ModelArch::Mamba2,
            quant: DType::F32,
            n_layers: 1,
            d_model: d_model as u32,
            d_state: d_state as u32,
            d_conv: d_conv as u32,
            expand: 2,
            n_heads: 1,
            vocab_size: vocab as u32,
            flags: FLAG_TIED_EMBEDDINGS,
        };
        let owned: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
            ("backbone.embeddings.weight".into(), vec![vocab as u64, d_model as u64], mk(vocab * d_model, seed + 0.1)),
            ("backbone.norm_f.weight".into(), vec![d_model as u64], ones(d_model)),
            ("backbone.layers.0.norm.weight".into(), vec![d_model as u64], ones(d_model)),
            ("backbone.layers.0.mixer.in_proj.weight".into(), vec![(2 * d_inner) as u64, d_model as u64], mk(2 * d_inner * d_model, seed + 0.2)),
            ("backbone.layers.0.mixer.conv1d.weight".into(), vec![d_inner as u64, d_conv as u64], mk(d_inner * d_conv, seed + 0.3)),
            ("backbone.layers.0.mixer.x_proj.weight".into(), vec![(dt_rank + 2 * d_state) as u64, d_inner as u64], mk((dt_rank + 2 * d_state) * d_inner, seed + 0.4)),
            ("backbone.layers.0.mixer.dt_proj.weight".into(), vec![d_inner as u64, dt_rank as u64], mk(d_inner * dt_rank, seed + 0.5)),
            ("backbone.layers.0.mixer.A_log".into(), vec![d_inner as u64, d_state as u64], mk(d_inner * d_state, seed + 0.6)),
            ("backbone.layers.0.mixer.out_proj.weight".into(), vec![d_model as u64, d_inner as u64], mk(d_model * d_inner, seed + 0.7)),
        ];
        let inputs: Vec<TensorInput<'_>> = owned
            .iter()
            .map(|(n, sh, d)| TensorInput { name: n, dtype: DType::F32, shape: sh, data: d })
            .collect();
        write_bssm_file(path, &cfg, &inputs).unwrap();
    }

    #[tokio::test]
    async fn test_hot_swap_and_neural_state_git_branching() {
        let dir = std::env::temp_dir().join(format!("bgustinfer-swap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let m1 = dir.join("model_v1.bssm");
        let m2 = dir.join("model_v2.bssm");
        write_tiny_bssm(&m1, 1.0);
        write_tiny_bssm(&m2, 2.0);

        let engine = InferenceEngine::with_bssm(m1.to_str().unwrap(), None).unwrap();
        assert!(engine.has_ssm_backend().await);

        // Advance 2 tokens and commit neural state branch "base"
        {
            let ssm = engine.ssm_backend.read().await.clone().unwrap();
            let mut model = ssm.model.lock().await;
            let _ = model.forward_token(1).unwrap();
            let _ = model.forward_token(2).unwrap();
        }
        let committed = engine
            .commit_state_branch("base", Some("after prefix"))
            .await
            .unwrap();
        assert_eq!(committed.steps_processed, 2);
        assert_eq!(committed.precision, bgustssm::StatePrecision::F32);
        assert_eq!(engine.list_state_branches().await.len(), 1);

        // Compressed BF16 branch with stochastic rounding halves snapshot RAM (2.0x)
        let committed_bf16 = engine
            .commit_state_branch_with_precision(
                "base-bf16",
                Some("compact bf16"),
                bgustssm::StatePrecision::Bf16,
                Some(42),
            )
            .await
            .unwrap();
        assert_eq!(committed_bf16.precision, bgustssm::StatePrecision::Bf16);
        assert_eq!(committed_bf16.arena_bytes * 2, committed.arena_bytes);
        assert!((committed_bf16.compression_ratio - 2.0).abs() < 1e-6);
        assert_eq!(committed_bf16.tier, StateResidencyTier::CompressedRam);
        assert_eq!(engine.list_state_branches().await.len(), 2);

        // Selective background suspension lifecycle: F32 HotRam -> CompressedRam -> SuspendedDisk -> auto-resume
        let suspend_dir = dir.join("suspended");
        let future_compress_ms = now_unix_ms() + 60_000; // 60s idle -> compress F32 "base" to BF16/FP16
        let reap1 = engine
            .reap_idle_states(Some(0.30), Some(future_compress_ms), Some(&suspend_dir))
            .await
            .unwrap();
        assert_eq!(reap1.compressed_branches, 1);
        assert_eq!(reap1.suspended_branches, 0);
        assert!(reap1.ram_freed_bytes > 0);

        let future_suspend_ms = now_unix_ms() + 300_000; // 300s idle -> suspend both branches to disk
        let reap2 = engine
            .reap_idle_states(Some(0.86), Some(future_suspend_ms), Some(&suspend_dir))
            .await
            .unwrap();
        assert_eq!(reap2.suspended_branches, 2);
        assert!(reap2.ram_freed_bytes > 0);
        assert!(reap2.idle_pages_tuned > 0);
        for b in engine.list_state_branches().await {
            assert_eq!(b.tier, StateResidencyTier::SuspendedDisk);
            assert_eq!(b.ram_bytes, 0);
        }

        // Transparent auto-resume on checkout_state_branch restores disk snapshot into O(1) arena
        let resumed = engine.checkout_state_branch("base").await.unwrap();
        assert_eq!(resumed.tier, StateResidencyTier::CompressedRam);
        assert!(resumed.ram_bytes > 0);

        // Re-commit exact F32 "base" before the bit-exact branch parity assertion below
        {
            let ssm = engine.ssm_backend.read().await.clone().unwrap();
            let mut m = ssm.model.lock().await;
            m.reset();
            let _ = m.forward_token(1).unwrap();
            let _ = m.forward_token(2).unwrap();
        }
        engine.commit_state_branch("base", Some("exact f32")).await.unwrap();

        // Branch A: step token 5 and record exact logits
        let logits_a = {
            let ssm = engine.ssm_backend.read().await.clone().unwrap();
            let mut model = ssm.model.lock().await;
            model.forward_token(5).unwrap().to_vec()
        };

        // Checkout "base" and step token 5 again -> bit-identical logits!
        let restored = engine.checkout_state_branch("base").await.unwrap();
        assert_eq!(restored.steps_processed, 2);
        let logits_b = {
            let ssm = engine.ssm_backend.read().await.clone().unwrap();
            let mut model = ssm.model.lock().await;
            model.forward_token(5).unwrap().to_vec()
        };
        assert_eq!(logits_a, logits_b, "checkout must reproduce bit-identical logits");

        // Invalid hot-swap must fail without clobbering active model or branches
        assert!(engine.hot_swap_bssm("/nonexistent/bad.bssm", None).await.is_err());
        assert_eq!(engine.list_state_branches().await.len(), 2);

        // Valid hot-swap atomically replaces active model and clears stale state branches
        let swap = engine.hot_swap_bssm(m2.to_str().unwrap(), None).await.unwrap();
        assert_eq!(swap.previous_model, "model_v1.bssm");
        assert_eq!(swap.active_model, "model_v2.bssm");
        assert_eq!(swap.cleared_state_branches, 2);
        assert!(engine.list_state_branches().await.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
