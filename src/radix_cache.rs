use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};
use tracing::info;

const DEFAULT_CAPACITY: usize = 1024;

#[derive(Debug)]
struct RadixNode {
    prefix: Vec<u32>,
    block_ids: Vec<usize>,
    children: HashMap<u32, RadixNode>,
    /// Monotonic access stamp (not wall clock) so LRU eviction is deterministic.
    last_access_seq: u64,
}

impl RadixNode {
    fn new(prefix: Vec<u32>) -> Self {
        Self {
            prefix,
            block_ids: Vec::new(),
            children: HashMap::new(),
            last_access_seq: 0,
        }
    }

    fn is_cached(&self) -> bool {
        !self.block_ids.is_empty()
    }
}

#[derive(Debug)]
struct RadixState {
    root: RadixNode,
    /// Number of nodes currently caching KV block ids.
    entries: usize,
    capacity: usize,
    access_clock: u64,
}

/// Prefix cache with bounded capacity and LRU eviction.
///
/// The whole tree lives behind ONE `Mutex<RadixState>`: no nested node locks,
/// so `match_prefix` and `insert_prefix` can never deadlock against each other
/// (the previous per-node `Arc<RwLock<RadixNode>>` design locked nodes in
/// traversal order under memory pressure).
#[derive(Clone)]
pub struct RadixAttentionTree {
    state: Arc<Mutex<RadixState>>,
}

impl Default for RadixAttentionTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixAttentionTree {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(RadixState {
                root: RadixNode::new(Vec::new()),
                entries: 0,
                capacity: capacity.max(1),
                access_clock: 0,
            })),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, RadixState> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn entry_count(&self) -> usize {
        self.lock_state().entries
    }

    pub fn capacity(&self) -> usize {
        self.lock_state().capacity
    }

    /// Returns `(matched_token_count, cached_block_ids)` for the longest stored
    /// prefix of `tokens`, refreshing the LRU stamps of the matched nodes.
    pub fn match_prefix(&self, tokens: &[u32]) -> (usize, Vec<usize>) {
        if tokens.is_empty() {
            return (0, Vec::new());
        }

        let mut state = self.lock_state();
        state.access_clock += 1;
        let access_seq = state.access_clock;

        let mut matched_len = 0;
        let mut cached_blocks = Vec::new();
        let mut node = &mut state.root;
        while matched_len < tokens.len() {
            let next_token = tokens[matched_len];
            let child = match node.children.get_mut(&next_token) {
                Some(child) => child,
                None => break,
            };
            let child_prefix_len = child.prefix.len();
            if matched_len + child_prefix_len <= tokens.len()
                && tokens[matched_len..matched_len + child_prefix_len] == child.prefix[..]
            {
                matched_len += child_prefix_len;
                cached_blocks.extend_from_slice(&child.block_ids);
                child.last_access_seq = access_seq;
                node = child;
            } else {
                break;
            }
        }

        (matched_len, cached_blocks)
    }

    /// Stores `block_ids` under `tokens`. Returns the block ids dropped by LRU
    /// eviction (empty when the tree stayed within capacity).
    pub fn insert_prefix(&self, tokens: &[u32], block_ids: &[usize]) -> Vec<usize> {
        if tokens.is_empty() {
            return Vec::new();
        }

        let mut state = self.lock_state();
        state.access_clock += 1;
        let access_seq = state.access_clock;

        let first_token = tokens[0];
        let node = state
            .root
            .children
            .entry(first_token)
            .or_insert_with(|| RadixNode::new(tokens.to_vec()));
        let newly_cached = node.block_ids.is_empty() && !block_ids.is_empty();
        node.block_ids.extend_from_slice(block_ids);
        node.last_access_seq = access_seq;
        if newly_cached {
            state.entries += 1;
        }

        info!("🌲 [RadixCache] Inserted prefix of {} tokens with {} blocks", tokens.len(), block_ids.len());

        if state.entries > state.capacity {
            return Self::evict_lru(&mut state);
        }
        Vec::new()
    }

    /// Evicts least-recently-used cached prefixes until the tree fits again.
    fn evict_lru(state: &mut RadixState) -> Vec<usize> {
        let mut evicted = Vec::new();
        while state.entries > state.capacity {
            let victim_path = match Self::find_lru_path(state) {
                Some(path) => path,
                None => break,
            };
            let (last_key, parent_path) = match victim_path.split_last() {
                Some(split) => split,
                None => break,
            };

            let Some(node) = parent_path
                .iter()
                .try_fold(&mut state.root, |curr, key| curr.children.get_mut(key))
            else {
                break;
            };

            let (blocks, childless) = match node.children.get_mut(last_key) {
                Some(victim) => (
                    std::mem::take(&mut victim.block_ids),
                    victim.children.is_empty(),
                ),
                None => break,
            };
            if blocks.is_empty() {
                break;
            }
            if childless {
                node.children.remove(last_key);
            }
            state.entries -= 1;
            info!("🍂 [RadixCache] LRU-evicted prefix with {} blocks (entries now {})", blocks.len(), state.entries);
            evicted.extend(blocks);
        }
        evicted
    }

    /// Walks the tree and returns the child-key path of the cached node with
    /// the smallest access stamp.
    fn find_lru_path(state: &RadixState) -> Option<Vec<u32>> {
        fn walk(node: &RadixNode, path: &mut Vec<u32>, best: &mut Option<(Vec<u32>, u64)>) {
            if node.is_cached() {
                let is_better = match best {
                    Some((_, best_seq)) => node.last_access_seq < *best_seq,
                    None => true,
                };
                if is_better {
                    *best = Some((path.clone(), node.last_access_seq));
                }
            }
            for (token, child) in &node.children {
                path.push(*token);
                walk(child, path, best);
                path.pop();
            }
        }

        let mut best: Option<(Vec<u32>, u64)> = None;
        walk(&state.root, &mut Vec::new(), &mut best);
        best.map(|(path, _)| path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_match_prefix() {
        let tree = RadixAttentionTree::new();
        tree.insert_prefix(&[1, 2, 3, 4], &[10, 11]);

        let (matched, blocks) = tree.match_prefix(&[1, 2, 3, 4, 5]);
        assert_eq!(matched, 4);
        assert_eq!(blocks, vec![10, 11]);

        let (matched_far, blocks_far) = tree.match_prefix(&[9, 9]);
        assert_eq!(matched_far, 0);
        assert!(blocks_far.is_empty());
    }

    #[test]
    fn test_capacity_limit_evicts_lru_entry() {
        let tree = RadixAttentionTree::with_capacity(2);
        tree.insert_prefix(&[1], &[10]);
        tree.insert_prefix(&[2], &[20]);
        tree.insert_prefix(&[3], &[30]);

        assert_eq!(tree.entry_count(), 2);
        // [1] is the least recently used prefix and must be gone.
        assert_eq!(tree.match_prefix(&[1]), (0, Vec::new()));
        assert_eq!(tree.match_prefix(&[2]).0, 1);
        assert_eq!(tree.match_prefix(&[3]).0, 1);
    }

    #[test]
    fn test_lru_refresh_on_match_keeps_hot_entry() {
        let tree = RadixAttentionTree::with_capacity(2);
        tree.insert_prefix(&[1], &[10]);
        tree.insert_prefix(&[2], &[20]);
        let _ = tree.match_prefix(&[1]); // refresh [1]
        tree.insert_prefix(&[3], &[30]); // must evict [2], not [1]

        assert_eq!(tree.match_prefix(&[1]).0, 1);
        assert_eq!(tree.match_prefix(&[2]), (0, Vec::new()));
    }

    #[test]
    fn test_eviction_returns_freed_block_ids() {
        let tree = RadixAttentionTree::with_capacity(1);
        tree.insert_prefix(&[1], &[10]);
        let evicted = tree.insert_prefix(&[2], &[20]);
        assert_eq!(evicted, vec![10]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_concurrent_insert_and_match_no_deadlock() {
        let tree = RadixAttentionTree::with_capacity(64);
        let mut handles = Vec::new();
        for task_id in 0..16u32 {
            let task_tree = tree.clone();
            handles.push(tokio::spawn(async move {
                for i in 0..50u32 {
                    let key = [task_id, i];
                    task_tree.insert_prefix(&key, &[task_id as usize]);
                    let _ = task_tree.match_prefix(&key);
                }
            }));
        }

        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            for handle in handles {
                handle.await.expect("worker task panicked");
            }
        })
        .await
        .expect("deadlock: concurrent radix cache access did not finish in time");

        assert!(tree.entry_count() <= 64);
    }
}
