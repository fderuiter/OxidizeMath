//! Shared in-memory cache of Rust source files and parsed `syn::File` ASTs.

use super::summary::FileAstSummary;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn read_sources_sequential(items: &[(String, &Path)]) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(items.len());
    for (key, path) in items {
        if let Ok(content) = std::fs::read_to_string(path) {
            out.push((key.clone(), content));
        }
    }
    out
}

fn summarize_sources_sequential(items: &[(String, String)]) -> Vec<(String, FileAstSummary)> {
    let mut out = Vec::with_capacity(items.len());
    for (key, content) in items {
        out.push((key.clone(), FileAstSummary::from_source(content)));
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_count(work_items: usize) -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .min(8)
        .min(work_items)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_sources_batch(pending: &[(String, &Path)]) -> Vec<(String, String)> {
    let workers = worker_count(pending.len());
    if workers <= 1 {
        return read_sources_sequential(pending);
    }
    let chunk_size = pending.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = pending
            .chunks(chunk_size)
            .map(|chunk| scope.spawn(move || read_sources_sequential(chunk)))
            .collect();
        let mut loaded = Vec::with_capacity(pending.len());
        for handle in handles {
            if let Ok(part) = handle.join() {
                loaded.extend(part);
            }
        }
        loaded
    })
}

#[cfg(target_arch = "wasm32")]
fn read_sources_batch(pending: &[(String, &Path)]) -> Vec<(String, String)> {
    read_sources_sequential(pending)
}

#[cfg(not(target_arch = "wasm32"))]
fn summarize_sources_parallel(pending: &[(String, String)]) -> Vec<(String, FileAstSummary)> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let workers = worker_count(pending.len());
    if workers <= 1 {
        return summarize_sources_sequential(pending);
    }
    let next_idx = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let next_idx = &next_idx;
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some((key, content)) = pending.get(idx) else {
                            break;
                        };
                        local.push((key.clone(), FileAstSummary::from_source(content)));
                    }
                    local
                })
            })
            .collect();
        let mut out = Vec::with_capacity(pending.len());
        for handle in handles {
            if let Ok(part) = handle.join() {
                out.extend(part);
            }
        }
        out
    })
}

#[cfg(target_arch = "wasm32")]
fn summarize_sources_parallel(pending: &[(String, String)]) -> Vec<(String, FileAstSummary)> {
    summarize_sources_sequential(pending)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn is_disk_cache_disabled_value(val: &str) -> bool {
    let trimmed = val.trim();
    trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
}

#[cfg(not(target_arch = "wasm32"))]
fn is_disk_cache_disabled_by_env() -> bool {
    std::env::var("OXIDIZE_NO_AST_CACHE")
        .ok()
        .is_some_and(|val| is_disk_cache_disabled_value(&val))
}

/// Cached UTF-8 source text and optional parsed syntax tree for a Rust file.
pub struct CachedRustFile {
    /// Raw UTF-8 source text of the Rust file.
    pub content: String,
    /// Parsed `syn::File` syntax tree, or `None` when syntax parsing failed.
    pub ast: Option<syn::File>,
}

/// In-memory cache ensuring each unique Rust file is parsed with `syn::parse_file` at most once.
#[derive(Default)]
pub struct AstCache {
    entries: HashMap<String, CachedRustFile>,
    summaries: HashMap<String, FileAstSummary>,
    prefetched: HashMap<String, String>,
    parse_calls: usize,
    #[cfg(not(target_arch = "wasm32"))]
    disk_cache: Option<super::disk_cache::SummaryDiskCache>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for AstCache {
    fn drop(&mut self) {
        self.flush_disk_cache();
    }
}

impl AstCache {
    /// Creates an empty in-memory [`AstCache`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`AstCache`] backed by the workspace persistent summary cache under
    /// `target/verification/ast_summary_cache.json` on native targets (no-op on `wasm32`,
    /// or when `OXIDIZE_NO_AST_CACHE` is set to `1` or `true`).
    pub fn with_workspace_disk_cache() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if is_disk_cache_disabled_by_env() {
                Self::new()
            } else {
                Self::with_disk_cache(super::disk_cache::default_disk_cache_path())
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::new()
        }
    }

    /// Creates an [`AstCache`] backed by a persistent summary cache at `path`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_disk_cache(path: std::path::PathBuf) -> Self {
        let mut cache = Self::default();
        cache.disk_cache = Some(super::disk_cache::SummaryDiskCache::unloaded(path));
        cache
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn with_disk_cache_in_workspace(
        path: std::path::PathBuf,
        workspace_root: std::path::PathBuf,
    ) -> Self {
        let mut cache = Self::default();
        cache.disk_cache = Some(
            super::disk_cache::SummaryDiskCache::unloaded_with_workspace_root(
                path,
                Some(workspace_root),
            ),
        );
        cache
    }

    pub(crate) fn ensure_disk_cache_loaded(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk_cache) = &mut self.disk_cache {
            disk_cache.ensure_loaded();
        }
    }

    /// Atomically writes any newly computed [`FileAstSummary`] records to the configured disk cache.
    pub fn flush_disk_cache(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk_cache) = &mut self.disk_cache {
            disk_cache.flush();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn lookup_disk_summary(&self, key: &str, content: &str) -> Option<FileAstSummary> {
        let disk_cache = self.disk_cache.as_ref()?;
        let hash = super::disk_cache::source_content_hash(content);
        disk_cache.lookup(key, &hash)
    }

    #[cfg(target_arch = "wasm32")]
    fn lookup_disk_summary(&self, _key: &str, _content: &str) -> Option<FileAstSummary> {
        None
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn record_disk_summary(&mut self, key: &str, content: &str, summary: &FileAstSummary) {
        if let Some(disk_cache) = &mut self.disk_cache {
            let hash = super::disk_cache::source_content_hash(content);
            disk_cache.record(key.to_string(), hash, summary.clone());
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn record_disk_summary(&mut self, _key: &str, _content: &str, _summary: &FileAstSummary) {}

    /// Normalizes a file path to a canonical forward-slash cache key without leading `./` prefixes
    /// and with internal `.` and `..` segments collapsed lexically.
    pub fn normalize_key<P: AsRef<Path>>(path: P) -> String {
        let norm = crate::path_utils::normalize_path(path);
        let leading_slash = norm.starts_with('/');
        let mut stack: Vec<&str> = Vec::new();
        for seg in norm.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                if let Some(&last) = stack.last()
                    && last != ".."
                {
                    stack.pop();
                    continue;
                }
                if !leading_slash {
                    stack.push("..");
                }
                continue;
            }
            stack.push(seg);
        }
        let joined = stack.join("/");
        if leading_slash {
            format!("/{joined}")
        } else {
            joined
        }
    }

    /// Returns the total number of `syn::parse_file` invocations performed by this cache.
    pub fn parse_calls(&self) -> usize {
        self.parse_calls
    }

    /// Returns the number of unique cached Rust files stored in this cache.
    pub fn len(&self) -> usize {
        let summary_only = self
            .summaries
            .keys()
            .filter(|k| !self.entries.contains_key(*k))
            .count();
        self.entries.len() + summary_only
    }

    /// Returns `true` when no Rust files have been cached yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.summaries.is_empty()
    }

    /// Returns an iterator over all unique normalized file keys currently stored in this cache.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        let entry_keys = self.entries.keys().map(String::as_str);
        let summary_only_keys = self
            .summaries
            .keys()
            .filter(|k| !self.entries.contains_key(*k))
            .map(String::as_str);
        entry_keys.chain(summary_only_keys)
    }

    /// Looks up a cached Rust file by normalized key.
    pub fn get(&self, key: &str) -> Option<&CachedRustFile> {
        self.entries.get(key)
    }

    /// Returns `true` when `key` already has either a parsed [`CachedRustFile`] or a [`FileAstSummary`].
    pub fn has_entry_or_summary(&self, key: &str) -> bool {
        self.entries.contains_key(key) || self.summaries.contains_key(key)
    }

    /// Looks up a cached [`FileAstSummary`] by normalized key.
    pub fn get_summary(&self, key: &str) -> Option<&FileAstSummary> {
        self.summaries.get(key)
    }

    /// Returns the prefetched or cached raw UTF-8 source text for `key`, if available.
    pub fn get_source_text(&self, key: &str) -> Option<&str> {
        if let Some(entry) = self.entries.get(key) {
            Some(&entry.content)
        } else {
            self.prefetched.get(key).map(String::as_str)
        }
    }

    /// Returns a cached [`FileAstSummary`] for `key`, computing it in place from an existing
    /// owner-thread [`CachedRustFile`] without re-parsing when necessary.
    pub fn get_or_compute_summary(&mut self, key: &str) -> Option<&FileAstSummary> {
        if !self.summaries.contains_key(key) {
            let entry = self.entries.get(key)?;
            let summary = FileAstSummary::from_parsed(&entry.content, entry.ast.as_ref());
            self.summaries.insert(key.to_string(), summary);
        }
        self.summaries.get(key)
    }

    /// Prefetches uncached UTF-8 Rust sources from `paths` into memory without invoking `syn::parse_file`.
    pub fn preload_sources<P: AsRef<Path>>(&mut self, paths: &[P]) {
        let mut pending: Vec<(String, &Path)> = Vec::new();
        let mut queued = HashSet::new();
        for raw_path in paths {
            let path = raw_path.as_ref();
            let key = Self::normalize_key(path);
            if !self.entries.contains_key(&key)
                && !self.prefetched.contains_key(&key)
                && queued.insert(key.clone())
            {
                pending.push((key, path));
            }
        }
        if pending.is_empty() {
            return;
        }
        for (key, content) in read_sources_batch(&pending) {
            self.prefetched.insert(key, content);
        }
    }

    /// Summarizes a batch of `(key, content)` pairs.
    ///
    /// Already-parsed owner-thread `syn::File` entries are summarized in place without re-parsing.
    /// Disk-cached summaries with matching content hashes are reused without invoking `syn::parse_file`,
    /// and all remaining uncached sources are parsed and summarized across scoped native worker
    /// threads, dropping `!Send` `syn::File` trees on each worker.
    pub fn summarize_sources_batch(&mut self, sources: Vec<(String, String)>) {
        self.ensure_disk_cache_loaded();
        let mut pending: Vec<(String, String)> = Vec::new();
        let mut queued = HashSet::new();
        for (key, content) in sources {
            if self.summaries.contains_key(&key) {
                continue;
            }
            if let Some(entry) = self.entries.get(&key) {
                let summary = FileAstSummary::from_parsed(&entry.content, entry.ast.as_ref());
                let entry_content = entry.content.clone();
                self.record_disk_summary(&key, &entry_content, &summary);
                self.summaries.insert(key, summary);
                continue;
            }
            if !queued.insert(key.clone()) {
                continue;
            }
            if let Some(summary) = self.lookup_disk_summary(&key, &content) {
                self.prefetched.insert(key.clone(), content);
                self.summaries.insert(key, summary);
                continue;
            }
            pending.push((key, content));
        }
        if pending.is_empty() {
            return;
        }
        let summary_map: HashMap<String, FileAstSummary> =
            summarize_sources_parallel(&pending).into_iter().collect();
        for (key, content) in pending {
            if let Some(summary) = summary_map.get(&key) {
                self.record_disk_summary(&key, &content, summary);
            }
            self.prefetched.insert(key, content);
        }
        for (key, summary) in summary_map {
            self.summaries.insert(key, summary);
            self.parse_calls += 1;
        }
    }

    /// Reads and summarizes all uncached filesystem `paths`, reusing valid disk-cache summaries,
    /// summarizing already-parsed entries in place, and dispatching misses to parallel workers.
    pub fn summarize_files_fs<P: AsRef<Path>>(&mut self, paths: &[P]) {
        self.ensure_disk_cache_loaded();
        let mut to_read: Vec<(String, &Path)> = Vec::new();
        let mut ready_sources: Vec<(String, String)> = Vec::new();
        let mut queued = HashSet::new();
        for raw_path in paths {
            let path = raw_path.as_ref();
            let key = Self::normalize_key(path);
            if self.summaries.contains_key(&key) {
                continue;
            }
            if let Some(entry) = self.entries.get(&key) {
                let summary = FileAstSummary::from_parsed(&entry.content, entry.ast.as_ref());
                let entry_content = entry.content.clone();
                self.record_disk_summary(&key, &entry_content, &summary);
                self.summaries.insert(key, summary);
                continue;
            }
            if !queued.insert(key.clone()) {
                continue;
            }
            if let Some(content) = self.prefetched.remove(&key) {
                ready_sources.push((key, content));
            } else {
                to_read.push((key, path));
            }
        }
        if !to_read.is_empty() {
            ready_sources.extend(read_sources_batch(&to_read));
        }
        if !ready_sources.is_empty() {
            self.summarize_sources_batch(ready_sources);
        }
        self.flush_disk_cache();
    }

    /// Parses `content` once with `syn::parse_file`, stores the entry at `key`, and returns a reference to it.
    pub fn insert_source(&mut self, key: String, content: String) -> &CachedRustFile {
        self.prefetched.remove(&key);
        self.summaries.remove(&key);
        let ast = syn::parse_file(&content).ok();
        self.parse_calls += 1;
        match self.entries.entry(key) {
            Entry::Occupied(mut occupied) => {
                occupied.insert(CachedRustFile { content, ast });
                occupied.into_mut()
            }
            Entry::Vacant(vacant) => vacant.insert(CachedRustFile { content, ast }),
        }
    }

    /// Returns the cached entry for `path`, reading from prefetched memory or the filesystem and parsing once on a cache miss.
    pub fn get_or_load_fs(&mut self, path: &Path) -> Option<&CachedRustFile> {
        let key = Self::normalize_key(path);
        match self.entries.entry(key) {
            Entry::Occupied(occupied) => Some(occupied.into_mut()),
            Entry::Vacant(vacant) => {
                let content = match self.prefetched.remove(vacant.key()) {
                    Some(prefetched) => prefetched,
                    None => std::fs::read_to_string(path).ok()?,
                };
                let ast = syn::parse_file(&content).ok();
                self.parse_calls += 1;
                Some(vacant.insert(CachedRustFile { content, ast }))
            }
        }
    }

    /// Returns the cached [`FileAstSummary`] for `path`, reading and summarizing once on a cache miss.
    pub fn get_or_load_summary_fs(&mut self, path: &Path) -> Option<&FileAstSummary> {
        let key = Self::normalize_key(path);
        if self.summaries.contains_key(&key) {
            return self.summaries.get(&key);
        }
        if self.entries.contains_key(&key) {
            return self.get_or_compute_summary(&key);
        }
        let content = match self.prefetched.remove(&key) {
            Some(prefetched) => prefetched,
            None => std::fs::read_to_string(path).ok()?,
        };
        self.ensure_disk_cache_loaded();
        if let Some(summary) = self.lookup_disk_summary(&key, &content) {
            self.prefetched.insert(key.clone(), content);
            self.summaries.insert(key.clone(), summary);
            return self.summaries.get(&key);
        }
        let summary = FileAstSummary::from_source(&content);
        self.record_disk_summary(&key, &content, &summary);
        self.prefetched.insert(key.clone(), content);
        self.summaries.insert(key.clone(), summary);
        self.parse_calls += 1;
        self.summaries.get(&key)
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
