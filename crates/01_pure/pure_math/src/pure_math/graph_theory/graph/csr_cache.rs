//! Pre-sized lazy CSR cache backing [`super::AdjGraph`].

use std::fmt;
use std::sync::{Mutex, OnceLock, PoisonError};

/// Pre-sized lazy CSR buffer cache for [`super::AdjGraph`].
///
/// Mutations (`record_node`, `record_edge`) reclaim any populated CSR buffers back into
/// `staging` via `ready.take()` and append zero placeholders in amortized $O(1)$ time.
/// On platforms such as macOS where `std::sync::Mutex` lazily heap-allocates its OS lock
/// on first acquisition, `staging` is eagerly primed once during mutation (or unread
/// `clone`) so the first read (`get_or_populate`) populates the pre-sized slices in place
/// with strictly zero heap allocations and publishes them in `ready` for lock-free reads.
pub(super) struct LazyCsrCache {
    staging: Mutex<Option<(Vec<usize>, Vec<usize>)>>,
    ready: OnceLock<(Vec<usize>, Vec<usize>)>,
    staging_primed: bool,
}

fn prime_mutex<T>(mutex: &Mutex<T>) {
    drop(mutex.lock().unwrap_or_else(PoisonError::into_inner));
}

impl LazyCsrCache {
    /// Creates an empty cache with zero initial heap allocations.
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            staging: Mutex::new(Some((Vec::new(), Vec::new()))),
            ready: OnceLock::new(),
            staging_primed: false,
        }
    }

    fn staging_mut(&mut self) -> &mut (Vec<usize>, Vec<usize>) {
        if !self.staging_primed {
            prime_mutex(&self.staging);
            self.staging_primed = true;
        }
        let slot = self
            .staging
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(buffers) = self.ready.take() {
            *slot = Some(buffers);
        }
        slot.get_or_insert_with(|| (Vec::new(), Vec::new()))
    }

    /// Reserves one additional row entry in `row_ptr` in amortized $O(1)$ time.
    pub(super) fn record_node(&mut self) {
        let (row_ptr, _) = self.staging_mut();
        if row_ptr.is_empty() {
            row_ptr.push(0);
        }
        row_ptr.push(0);
    }

    /// Reserves one (or two, for undirected non-self-loop edges) column entries in `col_ind`.
    pub(super) fn record_edge(&mut self, two_entries: bool) {
        let (_, col_ind) = self.staging_mut();
        col_ind.push(0);
        if two_entries {
            col_ind.push(0);
        }
    }

    /// Returns cached `(row_ptr, col_ind)` slices, populating them in place on first read.
    #[verified_engine::verified]
    pub(super) fn get_or_populate(&self, adj: &[Vec<(usize, usize)>]) -> (&[usize], &[usize]) {
        if adj.is_empty() {
            return (&[0usize][..], &[]);
        }
        let (row_ptr, col_ind) = self.ready.get_or_init(|| {
            let mut guard = self.staging.lock().unwrap_or_else(PoisonError::into_inner);
            let (mut row_ptr, mut col_ind) = guard.take().unwrap_or_default();
            drop(guard);
            populate_in_place(adj, &mut row_ptr, &mut col_ind);
            (row_ptr, col_ind)
        });
        (row_ptr.as_slice(), col_ind.as_slice())
    }
}

#[verified_engine::verified]
fn populate_in_place(adj: &[Vec<(usize, usize)>], row_ptr: &mut [usize], col_ind: &mut [usize]) {
    if let Some(first) = row_ptr.first_mut() {
        *first = 0;
    }
    let mut offset = 0usize;
    for (i, nbrs) in adj.iter().enumerate() {
        for &(v, _) in nbrs {
            if let Some(slot) = col_ind.get_mut(offset) {
                *slot = v;
            }
            offset += 1;
        }
        if let Some(slot) = row_ptr.get_mut(i + 1) {
            *slot = offset;
        }
    }
}

impl Clone for LazyCsrCache {
    fn clone(&self) -> Self {
        if let Some(ready) = self.ready.get() {
            let cloned_ready = OnceLock::new();
            let _ = cloned_ready.set(ready.clone());
            return Self {
                staging: Mutex::new(None),
                ready: cloned_ready,
                staging_primed: false,
            };
        }
        let cloned_staging = {
            let guard = self.staging.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        if let Some(staging) = cloned_staging {
            let needs_prime = !staging.0.is_empty();
            let mutex = Mutex::new(Some(staging));
            if needs_prime {
                prime_mutex(&mutex);
            }
            Self {
                staging: mutex,
                ready: OnceLock::new(),
                staging_primed: needs_prime,
            }
        } else {
            let cloned_ready = OnceLock::new();
            let _ = cloned_ready.set(self.ready.wait().clone());
            Self {
                staging: Mutex::new(None),
                ready: cloned_ready,
                staging_primed: false,
            }
        }
    }
}

impl fmt::Debug for LazyCsrCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("LazyCsrCache");
        if let Some((row_ptr, col_ind)) = self.ready.get() {
            s.field("initialized", &true)
                .field("row_ptr_len", &row_ptr.len())
                .field("col_ind_len", &col_ind.len());
        } else {
            s.field("initialized", &false);
            let guard = self.staging.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((row_ptr, col_ind)) = guard.as_ref() {
                s.field("row_ptr_len", &row_ptr.len())
                    .field("col_ind_len", &col_ind.len());
            }
        }
        s.finish()
    }
}
