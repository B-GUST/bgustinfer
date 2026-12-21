use libloading::{Library, Symbol};
use std::ffi::CString;
use std::os::raw::{c_char, c_void};
use std::path::Path;
use std::sync::Arc;
use tracing::{info, warn};

pub type LlamaModelPtr = *mut c_void;
pub type LlamaContextPtr = *mut c_void;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LlamaModelParams {
    pub n_gpu_layers: i32,
    pub main_gpu: i32,
    pub tensor_split: *const f32,
    pub rpc_servers: *const c_char,
    pub progress_callback: Option<extern "C" fn(progress: f32, user_data: *mut c_void) -> bool>,
    pub progress_callback_user_data: *mut c_void,
    pub kv_overrides: *const c_void,
    pub vocab_only: bool,
    pub use_mmap: bool,
    pub use_mlock: bool,
    pub check_tensors: bool,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct LlamaContextParams {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub rope_scaling_type: i32,
    pub pooling_type: i32,
    pub attention_type: i32,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub cb_eval: *mut c_void,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: i32,
    pub type_v: i32,
    pub logits_all: bool,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub flash_attn: bool,
    pub no_perf: bool,
}

type FnLlamaBackendInit = unsafe extern "C" fn();
type FnLlamaBackendFree = unsafe extern "C" fn();
type FnLlamaModelDefaultParams = unsafe extern "C" fn() -> LlamaModelParams;
type FnLlamaContextDefaultParams = unsafe extern "C" fn() -> LlamaContextParams;
type FnLlamaModelLoadFromFile = unsafe extern "C" fn(path: *const c_char, params: LlamaModelParams) -> LlamaModelPtr;
type FnLlamaInitFromModel = unsafe extern "C" fn(model: LlamaModelPtr, params: LlamaContextParams) -> LlamaContextPtr;
type FnLlamaModelFree = unsafe extern "C" fn(model: LlamaModelPtr);
type FnLlamaFree = unsafe extern "C" fn(ctx: LlamaContextPtr);

pub struct NativeLlamaBackend {
    pub lib: Option<Arc<Library>>,
    pub is_loaded: bool,
    pub fn_model_default_params: Option<FnLlamaModelDefaultParams>,
    pub fn_context_default_params: Option<FnLlamaContextDefaultParams>,
    pub fn_model_load_from_file: Option<FnLlamaModelLoadFromFile>,
    pub fn_init_from_model: Option<FnLlamaInitFromModel>,
    pub fn_model_free: Option<FnLlamaModelFree>,
    pub fn_free: Option<FnLlamaFree>,
}

impl NativeLlamaBackend {
    pub fn load_default() -> Self {
        let mut possible_paths: Vec<String> = Vec::new();
        if let Ok(env_path) = std::env::var("LLAMA_LIB_PATH") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                possible_paths.push(trimmed.to_string());
            }
        }
        possible_paths.push("/usr/local/lib/libllama.so".to_string());
        possible_paths.push("libllama.so".to_string());

        for p in &possible_paths {
            let is_bare_name = !p.contains('/');
            if is_bare_name || Path::new(p).exists() {
                unsafe {
                    match Library::new(p) {
                        Ok(lib) => {
                            let lib_arc = Arc::new(lib);
                            info!("⚡ [NativeFFI] Dynamically loaded native CUDA library: {}", p);

                            let fn_backend_init: Option<Symbol<FnLlamaBackendInit>> = lib_arc.get(b"llama_backend_init\0").ok();
                            if let Some(init) = fn_backend_init {
                                init();
                                info!("🚀 [NativeFFI] LLAMA CUDA Backend initialized in Rust process");
                            }

                            let fn_model_default_params = lib_arc.get(b"llama_model_default_params\0").ok().map(|s| *s);
                            let fn_context_default_params = lib_arc.get(b"llama_context_default_params\0").ok().map(|s| *s);
                            let fn_model_load_from_file = lib_arc.get(b"llama_model_load_from_file\0").ok().map(|s| *s);
                            let fn_init_from_model = lib_arc.get(b"llama_init_from_model\0").ok().map(|s| *s);
                            let fn_model_free = lib_arc.get(b"llama_model_free\0").ok().map(|s| *s);
                            let fn_free = lib_arc.get(b"llama_free\0").ok().map(|s| *s);

                            return Self {
                                lib: Some(lib_arc),
                                is_loaded: true,
                                fn_model_default_params,
                                fn_context_default_params,
                                fn_model_load_from_file,
                                fn_init_from_model,
                                fn_model_free,
                                fn_free,
                            };
                        }
                        Err(e) => {
                            warn!("⚠️ [NativeFFI] Failed loading {}: {:?}", p, e);
                        }
                    }
                }
            }
        }

        warn!("⚠️ [NativeFFI] Dynamic libllama.so not found on standard paths. Using fallback backend driver.");
        Self {
            lib: None,
            is_loaded: false,
            fn_model_default_params: None,
            fn_context_default_params: None,
            fn_model_load_from_file: None,
            fn_init_from_model: None,
            fn_model_free: None,
            fn_free: None,
        }
    }

    pub unsafe fn load_model_to_vram(&self, path: &str, n_gpu_layers: i32) -> Option<LlamaModelPtr> {
        let load_fn = self.fn_model_load_from_file?;
        let default_params_fn = self.fn_model_default_params?;
        
        let c_path = CString::new(path).ok()?;
        let mut model_params = default_params_fn();
        model_params.n_gpu_layers = n_gpu_layers;

        let model_ptr = load_fn(c_path.as_ptr(), model_params);
        if !model_ptr.is_null() {
            info!("🧠 [NativeFFI] Successfully loaded model '{}' into GPU VRAM (n_gpu_layers={})", path, n_gpu_layers);
            Some(model_ptr)
        } else {
            None
        }
    }

    pub unsafe fn free_model(&self, model_ptr: LlamaModelPtr) {
        if let Some(free_fn) = self.fn_model_free {
            if !model_ptr.is_null() {
                free_fn(model_ptr);
                info!("🧹 [NativeFFI] Freed model from VRAM memory space");
            }
        }
    }
}
