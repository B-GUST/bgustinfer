use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use tracing::info;

#[derive(Debug, Clone)]
pub struct PhysicalBlock {
    pub block_id: usize,
    pub ref_count: usize,
    pub is_free: bool,
}

/// Single source of truth for the KV allocator.
///
/// `free_blocks` and `allocated_tables` live behind ONE mutex. The previous
/// design used two independent `Arc<Mutex<..>>` and locked them in opposite
/// order (`allocate_for_request`: free_blocks -> allocated_tables,
/// `free_request`: allocated_tables -> free_blocks), which is the classic ABBA
/// deadlock. With one state mutex the lock order is trivially total.
#[derive(Debug)]
struct KvState {
    free_blocks: VecDeque<usize>,
    allocated_tables: HashMap<String, Vec<usize>>,
}

#[derive(Clone)]
pub struct PagedKvCache {
    block_size_tokens: usize,
    total_blocks: usize,
    state: Arc<Mutex<KvState>>,
}

impl PagedKvCache {
    pub fn new(total_blocks: usize, block_size_tokens: usize) -> Self {
        let block_size_tokens = block_size_tokens.max(1);
        let mut free_blocks = VecDeque::with_capacity(total_blocks);
        for id in 0..total_blocks {
            free_blocks.push_back(id);
        }

        Self {
            block_size_tokens,
            total_blocks,
            state: Arc::new(Mutex::new(KvState {
                free_blocks,
                allocated_tables: HashMap::new(),
            })),
        }
    }

    /// The state is always mutated under this single lock. If a previous holder
    /// panicked we recover the guard instead of poisoning every future call.
    fn lock_state(&self) -> MutexGuard<'_, KvState> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Allocates the KV blocks needed for `num_tokens` and returns an RAII
    /// guard. The blocks are returned to the free pool exactly once: when the
    /// guard is dropped — including on early `?` error paths.
    pub fn allocate_for_request(&self, request_id: &str, num_tokens: usize) -> Option<KvBlockGuard> {
        let blocks_needed = (num_tokens + self.block_size_tokens - 1) / self.block_size_tokens;
        let mut state = self.lock_state();

        if state.free_blocks.len() < blocks_needed {
            return None;
        }

        let mut allocated = Vec::with_capacity(blocks_needed);
        for _ in 0..blocks_needed {
            if let Some(block_id) = state.free_blocks.pop_front() {
                allocated.push(block_id);
            }
        }
        state.allocated_tables.insert(request_id.to_string(), allocated.clone());
        let free_left = state.free_blocks.len();
        drop(state);

        info!("🧠 [PagedKvCache] Allocated {} blocks for request '{}' (Total free: {})", blocks_needed, request_id, free_left);
        Some(KvBlockGuard {
            cache: self.clone(),
            request_id: request_id.to_string(),
            blocks: allocated,
            released: false,
        })
    }

    pub fn free_request(&self, request_id: &str) {
        let mut state = self.lock_state();
        if let Some(blocks) = state.allocated_tables.remove(request_id) {
            for b in blocks {
                state.free_blocks.push_back(b);
            }
            info!("🧠 [PagedKvCache] Freed blocks for request '{}' (Total free: {})", request_id, state.free_blocks.len());
        }
    }

    pub fn free_blocks_count(&self) -> usize {
        self.lock_state().free_blocks.len()
    }

    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    pub fn block_size_tokens(&self) -> usize {
        self.block_size_tokens
    }

    pub fn allocated_block_ids(&self, request_id: &str) -> Vec<usize> {
        self.lock_state()
            .allocated_tables
            .get(request_id)
            .cloned()
            .unwrap_or_default()
    }
}

/// RAII guard over one request's paged KV blocks.
///
/// Holding the guard keeps the blocks allocated; dropping it (or calling
/// [`KvBlockGuard::release`]) gives them back to the free pool exactly once.
pub struct KvBlockGuard {
    cache: PagedKvCache,
    request_id: String,
    blocks: Vec<usize>,
    released: bool,
}

impl KvBlockGuard {
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    pub fn block_ids(&self) -> &[usize] {
        &self.blocks
    }

    /// Frees the blocks immediately. Dropping afterwards is a no-op.
    pub fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if !self.released {
            self.released = true;
            self.cache.free_request(&self.request_id);
        }
    }
}

impl Drop for KvBlockGuard {
    fn drop(&mut self) {
        self.release_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allocate_and_free_roundtrip() {
        let cache = PagedKvCache::new(8, 16);
        let guard = cache.allocate_for_request("req_a", 32).expect("blocks available");
        assert_eq!(guard.block_ids().len(), 2);
        assert_eq!(cache.free_blocks_count(), 6);
        assert_eq!(cache.allocated_block_ids("req_a"), guard.block_ids().to_vec());
        drop(guard);
        assert_eq!(cache.free_blocks_count(), 8);
    }

    #[test]
    fn test_allocation_exhaustion_returns_none() {
        let cache = PagedKvCache::new(2, 16);
        let _first = cache.allocate_for_request("req_a", 32).expect("2 blocks available");
        assert!(cache.allocate_for_request("req_b", 16).is_none());
    }

    #[test]
    fn test_raii_guard_frees_blocks_on_error_path() {
        fn failing_request(cache: &PagedKvCache) -> anyhow::Result<()> {
            let _guard = cache
                .allocate_for_request("req_err", 48)
                .ok_or_else(|| anyhow::anyhow!("oom"))?;
            // Simulated failure after allocation: `?` returns early and the
            // guard must give the KV blocks back.
            Err(anyhow::anyhow!("simulated failure"))
        }

        let cache = PagedKvCache::new(4, 16);
        assert!(failing_request(&cache).is_err());
        assert_eq!(cache.free_blocks_count(), cache.total_blocks());
    }

    #[test]
    fn test_explicit_release_is_idempotent() {
        let cache = PagedKvCache::new(4, 16);
        let guard = cache.allocate_for_request("req_r", 16).expect("blocks available");
        guard.release();
        assert_eq!(cache.free_blocks_count(), 4);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_concurrent_alloc_free_no_deadlock_no_leaks() {
        let cache = PagedKvCache::new(32, 16);
        let mut handles = Vec::new();
        for task_id in 0..16 {
            let task_cache = cache.clone();
            handles.push(tokio::spawn(async move {
                for i in 0..50 {
                    let request_id = format!("req_{}_{}", task_id, i);
                    if let Some(guard) = task_cache.allocate_for_request(&request_id, 24) {
                        tokio::task::yield_now().await;
                        drop(guard);
                    }
                }
            }));
        }

        // If the allocator ever deadlocks (ABBA) this times out instead of
        // hanging the whole test binary.
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            for handle in handles {
                handle.await.expect("worker task panicked");
            }
        })
        .await
        .expect("deadlock: concurrent allocate/free did not finish in time");

        assert_eq!(cache.free_blocks_count(), cache.total_blocks());
        assert!(cache.allocated_block_ids("req_0_0").is_empty());
    }
}
