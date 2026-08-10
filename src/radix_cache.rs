use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::info;

#[derive(Debug, Clone)]
pub struct RadixNode {
    pub prefix: Vec<u32>,
    pub block_ids: Vec<usize>,
    pub children: HashMap<u32, Arc<RwLock<RadixNode>>>,
    pub last_accessed_secs: u64,
}

impl RadixNode {
    pub fn new(prefix: Vec<u32>) -> Self {
        Self {
            prefix,
            block_ids: Vec::new(),
            children: HashMap::new(),
            last_accessed_secs: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        }
    }
}

#[derive(Clone)]
pub struct RadixAttentionTree {
    root: Arc<RwLock<RadixNode>>,
}

impl RadixAttentionTree {
    pub fn new() -> Self {
        Self {
            root: Arc::new(RwLock::new(RadixNode::new(Vec::new()))),
        }
    }

    pub async fn match_prefix(&self, tokens: &[u32]) -> (usize, Vec<usize>) {
        if tokens.is_empty() {
            return (0, Vec::new());
        }

        let mut matched_len = 0;
        let mut cached_blocks = Vec::new();
        let mut current_node = Arc::clone(&self.root);

        loop {
            if matched_len >= tokens.len() {
                break;
            }

            let child_opt = {
                let node = current_node.read().await;
                let next_token = tokens[matched_len];
                node.children.get(&next_token).cloned()
            };

            if let Some(child) = child_opt {
                let child_node = child.read().await;
                let child_prefix_len = child_node.prefix.len();
                if tokens.len() >= matched_len + child_prefix_len
                    && tokens[matched_len..matched_len + child_prefix_len] == child_node.prefix[..]
                {
                    matched_len += child_prefix_len;
                    cached_blocks.extend_from_slice(&child_node.block_ids);
                    drop(child_node);
                    current_node = child;
                    continue;
                }
            }
            break;
        }

        (matched_len, cached_blocks)
    }

    pub async fn insert_prefix(&self, tokens: &[u32], block_ids: &[usize]) {
        if tokens.is_empty() {
            return;
        }
        let mut root = self.root.write().await;
        let first_token = tokens[0];
        
        let child = root.children.entry(first_token).or_insert_with(|| {
            Arc::new(RwLock::new(RadixNode::new(tokens.to_vec())))
        });

        let mut child_node = child.write().await;
        child_node.block_ids.extend_from_slice(block_ids);
        info!("🌲 [RadixCache] Inserted prefix of {} tokens with {} blocks", tokens.len(), block_ids.len());
    }
}
