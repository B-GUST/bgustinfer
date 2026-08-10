use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::info;

#[derive(Debug, Clone)]
pub struct PhysicalBlock {
    pub block_id: usize,
    pub ref_count: usize,
    pub is_free: bool,
}

#[derive(Clone)]
pub struct PagedKvCache {
    block_size_tokens: usize,
    total_blocks: usize,
    free_blocks: Arc<Mutex<VecDeque<usize>>>,
    allocated_tables: Arc<Mutex<HashMap<String, Vec<usize>>>>,
}

impl PagedKvCache {
    pub fn new(total_blocks: usize, block_size_tokens: usize) -> Self {
        let mut free_queue = VecDeque::with_capacity(total_blocks);
        for id in 0..total_blocks {
            free_queue.push_back(id);
        }

        Self {
            block_size_tokens,
            total_blocks,
            free_blocks: Arc::new(Mutex::new(free_queue)),
            allocated_tables: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub async fn allocate_for_request(&self, request_id: &str, num_tokens: usize) -> Option<Vec<usize>> {
        let blocks_needed = (num_tokens + self.block_size_tokens - 1) / self.block_size_tokens;
        let mut free_queue = self.free_blocks.lock().await;

        if free_queue.len() < blocks_needed {
            return None;
        }

        let mut allocated = Vec::with_capacity(blocks_needed);
        for _ in 0..blocks_needed {
            if let Some(block_id) = free_queue.pop_front() {
                allocated.push(block_id);
            }
        }

        let mut tables = self.allocated_tables.lock().await;
        tables.insert(request_id.to_string(), allocated.clone());

        info!("🧠 [PagedKvCache] Allocated {} blocks for request '{}' (Total free: {})", blocks_needed, request_id, free_queue.len());
        Some(allocated)
    }

    pub async fn free_request(&self, request_id: &str) {
        let mut tables = self.allocated_tables.lock().await;
        if let Some(blocks) = tables.remove(request_id) {
            let mut free_queue = self.free_blocks.lock().await;
            for b in blocks {
                free_queue.push_back(b);
            }
            info!("🧠 [PagedKvCache] Freed blocks for request '{}' (Total free: {})", request_id, free_queue.len());
        }
    }

    pub async fn free_blocks_count(&self) -> usize {
        self.free_blocks.lock().await.len()
    }

    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    pub fn block_size_tokens(&self) -> usize {
        self.block_size_tokens
    }
}
