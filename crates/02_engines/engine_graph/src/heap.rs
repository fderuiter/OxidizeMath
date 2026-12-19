// [cite:engine_graph]
//! Zero-allocation indexed binary min-heap backed by caller `SolverWorkspace` slices.

use crate::csr::NO_VERTEX;

/// Indexed binary min-heap over vertex indices `0..n` with `f64` priority keys.
///
/// Supports $O(\log n)$ `push_or_decrease` and `pop_min` with bounded capacity `n` and zero heap allocation.
pub(crate) struct IndexedMinHeap<'a> {
    keys: &'a mut [f64],
    heap: &'a mut [usize],
    pos: &'a mut [usize],
    len: usize,
}

impl<'a> IndexedMinHeap<'a> {
    /// Initializes an empty indexed min-heap over pre-carved `n`-element slices.
    #[inline]
    pub(crate) fn new(keys: &'a mut [f64], heap: &'a mut [usize], pos: &'a mut [usize]) -> Self {
        pos.fill(NO_VERTEX);
        Self {
            keys,
            heap,
            pos,
            len: 0,
        }
    }

    /// Resets the heap to empty without reallocating.
    #[inline]
    pub(crate) fn clear(&mut self) {
        for i in 0..self.len {
            self.pos[self.heap[i]] = NO_VERTEX;
        }
        self.len = 0;
    }

    /// Inserts `node` with `key`, or decreases its key if already present.
    #[inline]
    pub(crate) fn push_or_decrease(&mut self, node: usize, key: f64) {
        let p = self.pos[node];
        if p == NO_VERTEX {
            let idx = self.len;
            self.keys[node] = key;
            self.heap[idx] = node;
            self.pos[node] = idx;
            self.len = idx + 1;
            self.sift_up(idx);
        } else if key < self.keys[node] {
            self.keys[node] = key;
            self.sift_up(p);
        }
    }

    /// Removes and returns the `(node, key)` pair with minimum key, or `None` when empty.
    #[inline]
    pub(crate) fn pop_min(&mut self) -> Option<(usize, f64)> {
        if self.len == 0 {
            return None;
        }
        let top = self.heap[0];
        let top_key = self.keys[top];
        self.pos[top] = NO_VERTEX;
        self.len -= 1;
        if self.len > 0 {
            let last = self.heap[self.len];
            self.heap[0] = last;
            self.pos[last] = 0;
            self.sift_down(0);
        }
        Some((top, top_key))
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        let node = self.heap[idx];
        let key = self.keys[node];
        while idx > 0 {
            let parent_idx = (idx - 1) >> 1;
            let parent = self.heap[parent_idx];
            if key < self.keys[parent] {
                self.heap[idx] = parent;
                self.pos[parent] = idx;
                idx = parent_idx;
            } else {
                break;
            }
        }
        self.heap[idx] = node;
        self.pos[node] = idx;
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let node = self.heap[idx];
        let key = self.keys[node];
        loop {
            let left = (idx << 1) + 1;
            if left >= self.len {
                break;
            }
            let right = left + 1;
            let mut best = left;
            if right < self.len && self.keys[self.heap[right]] < self.keys[self.heap[left]] {
                best = right;
            }
            let best_node = self.heap[best];
            if self.keys[best_node] < key {
                self.heap[idx] = best_node;
                self.pos[best_node] = idx;
                idx = best;
            } else {
                break;
            }
        }
        self.heap[idx] = node;
        self.pos[node] = idx;
    }
}
