//! Native-only persistent disk cache for [`FileAstSummary`] records keyed by canonical
//! workspace-relative path, schema version, build-time extractor fingerprint, and deterministic
//! SHA-256 content hash.

use super::proof_digest::sha256_hex;
use super::summary::FileAstSummary;
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::OpenOptions;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

/// Current on-disk JSON schema version for cached [`FileAstSummary`] records.
pub(crate) const AST_SUMMARY_CACHE_SCHEMA_VERSION: u32 = 2;

/// Build-time SHA-256 fingerprint of all AST and citation extractor source files.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const AST_EXTRACTOR_FINGERPRINT: &str = env!("OXIDIZE_AST_EXTRACTOR_FINGERPRINT");

/// Workspace-relative default path for the persistent AST summary cache.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const DEFAULT_DISK_CACHE_REL_PATH: &str = "target/verification/ast_summary_cache.json";

#[cfg(not(target_arch = "wasm32"))]
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Single persisted AST summary record validated by a deterministic source content hash.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct DiskSummaryRecord {
    /// Deterministic SHA-256 hex digest of the raw UTF-8 source text.
    pub(crate) content_hash: String,
    /// Cached fused AST summary extracted from that exact source text.
    pub(crate) summary: FileAstSummary,
}

/// Top-level JSON envelope persisted to `target/verification/ast_summary_cache.json`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct AstSummaryDiskCacheFile {
    /// Schema version incremented whenever [`FileAstSummary`] extraction semantics change.
    pub(crate) schema_version: u32,
    /// Build-time SHA-256 fingerprint over AST and citation extractor source files.
    pub(crate) extractor_fingerprint: String,
    /// Canonical file path keys mapped to hashed summary records.
    pub(crate) entries: BTreeMap<String, DiskSummaryRecord>,
}

/// Computes a deterministic SHA-256 hex digest for raw UTF-8 source text.
#[must_use]
pub(crate) fn source_content_hash(content: &str) -> String {
    sha256_hex(content.as_bytes())
}

/// Resolves the default persistent disk cache path under `<workspace_root>/target/verification/`.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn default_disk_cache_path() -> PathBuf {
    match crate::workspace::find_workspace_root() {
        Some(root) => root.join(DEFAULT_DISK_CACHE_REL_PATH),
        None => PathBuf::from(DEFAULT_DISK_CACHE_REL_PATH),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn canonical_workspace_root() -> Option<PathBuf> {
    let root = crate::workspace::find_workspace_root()?;
    Some(std::fs::canonicalize(&root).unwrap_or(root))
}

#[cfg(not(target_arch = "wasm32"))]
fn strip_root_prefix(norm_key: &str, norm_root: &str) -> Option<String> {
    let trimmed_root = norm_root.trim_end_matches('/');
    let rest = norm_key.strip_prefix(trimmed_root)?;
    let rel = rest.strip_prefix('/')?;
    if rel.is_empty() {
        None
    } else {
        Some(rel.to_string())
    }
}

/// Canonicalizes a normalized cache key relative to `workspace_root` so absolute and relative
/// paths to the same workspace source file share one disk-cache key.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn canonicalize_disk_key(workspace_root: Option<&Path>, key: &str) -> String {
    let norm_key = super::AstCache::normalize_key(key);
    let Some(ws_root) = workspace_root else {
        return norm_key;
    };
    let norm_root = super::AstCache::normalize_key(ws_root);
    if let Some(rel) = strip_root_prefix(&norm_key, &norm_root) {
        return rel;
    }
    let key_path = Path::new(&norm_key);
    if key_path.is_absolute() {
        if let Ok(canon) = std::fs::canonicalize(key_path) {
            let canon_norm = super::AstCache::normalize_key(&canon);
            if let Some(rel) = strip_root_prefix(&canon_norm, &norm_root) {
                return rel;
            }
        }
        return norm_key;
    }
    if ws_root.join(key_path).exists() {
        return norm_key;
    }
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join(key_path);
        if candidate.exists()
            && let Ok(canon) = std::fs::canonicalize(&candidate)
        {
            let canon_norm = super::AstCache::normalize_key(&canon);
            if let Some(rel) = strip_root_prefix(&canon_norm, &norm_root) {
                return rel;
            }
        }
    }
    norm_key
}

#[cfg(not(target_arch = "wasm32"))]
fn is_non_workspace_key(key: &str) -> bool {
    Path::new(key).is_absolute() || key == ".." || key.starts_with("../")
}

#[cfg(not(target_arch = "wasm32"))]
fn prune_stale_workspace_entries(
    entries: &mut BTreeMap<String, DiskSummaryRecord>,
    workspace_root: &Path,
) {
    entries.retain(|key, _| is_non_workspace_key(key) || workspace_root.join(key).is_file());
}

#[cfg(not(target_arch = "wasm32"))]
fn read_valid_cache_entries(path: &Path) -> Option<BTreeMap<String, DiskSummaryRecord>> {
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed = serde_json::from_str::<AstSummaryDiskCacheFile>(&raw).ok()?;
    if parsed.schema_version != AST_SUMMARY_CACHE_SCHEMA_VERSION
        || parsed.extractor_fingerprint != AST_EXTRACTOR_FINGERPRINT
    {
        return None;
    }
    Some(parsed.entries)
}

#[cfg(not(target_arch = "wasm32"))]
fn lock_file_path(cache_path: &Path) -> PathBuf {
    let file_name = cache_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ast_summary_cache.json");
    let lock_name = format!(".{file_name}.lock");
    cache_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from(&lock_name), |p| p.join(&lock_name))
}

/// Lazy-loaded native disk cache backing [`super::AstCache`] summary lookups and locked atomic
/// merge writes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct SummaryDiskCache {
    path: PathBuf,
    workspace_root: Option<PathBuf>,
    loaded: bool,
    dirty: bool,
    entries: BTreeMap<String, DiskSummaryRecord>,
    pending_writes: BTreeMap<String, DiskSummaryRecord>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SummaryDiskCache {
    /// Creates an unloaded disk cache targeting `path` using the discovered workspace root.
    pub(crate) fn unloaded(path: PathBuf) -> Self {
        Self::unloaded_with_workspace_root(path, canonical_workspace_root())
    }

    /// Creates an unloaded disk cache targeting `path` with an explicit canonical `workspace_root`.
    pub(crate) fn unloaded_with_workspace_root(
        path: PathBuf,
        workspace_root: Option<PathBuf>,
    ) -> Self {
        let canonical_root = workspace_root.map(|r| std::fs::canonicalize(&r).unwrap_or(r));
        Self {
            path,
            workspace_root: canonical_root,
            loaded: false,
            dirty: false,
            entries: BTreeMap::new(),
            pending_writes: BTreeMap::new(),
        }
    }

    /// Loads existing valid cache entries from disk once, safely ignoring missing, corrupt,
    /// schema-mismatched, or extractor-fingerprint-mismatched cache files.
    pub(crate) fn ensure_loaded(&mut self) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        if let Some(entries) = read_valid_cache_entries(&self.path) {
            self.entries = entries;
        }
    }

    /// Looks up a cached [`FileAstSummary`] matching both canonicalized `key` and `content_hash`.
    pub(crate) fn lookup(&self, key: &str, content_hash: &str) -> Option<FileAstSummary> {
        let disk_key = canonicalize_disk_key(self.workspace_root.as_deref(), key);
        self.entries
            .get(&disk_key)
            .filter(|rec| rec.content_hash == content_hash)
            .map(|rec| rec.summary.clone())
    }

    /// Records or updates a summary entry in memory and queues it for locked merge on flush.
    pub(crate) fn record(&mut self, key: String, content_hash: String, summary: FileAstSummary) {
        let disk_key = canonicalize_disk_key(self.workspace_root.as_deref(), &key);
        if let Some(existing) = self.entries.get(&disk_key)
            && existing.content_hash == content_hash
            && existing.summary == summary
        {
            return;
        }
        let rec = DiskSummaryRecord {
            content_hash,
            summary,
        };
        self.entries.insert(disk_key.clone(), rec.clone());
        self.pending_writes.insert(disk_key, rec);
        self.dirty = true;
    }

    /// Acquires an exclusive advisory lock on a sibling lock file, reloads matching on-disk
    /// entries, merges local mutations, prunes deleted workspace-relative files, and atomically
    /// replaces the cache file. Any I/O or lock error is ignored safely.
    pub(crate) fn flush(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let local_writes = std::mem::take(&mut self.pending_writes);
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
            && std::fs::create_dir_all(parent).is_err()
        {
            return;
        }
        let lock_path = lock_file_path(&self.path);
        let Ok(lock_file) = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
        else {
            return;
        };
        if lock_file.lock().is_err() {
            return;
        }

        let mut merged = read_valid_cache_entries(&self.path).unwrap_or_default();
        for (key, rec) in local_writes {
            merged.insert(key, rec);
        }
        if let Some(ws_root) = &self.workspace_root {
            prune_stale_workspace_entries(&mut merged, ws_root);
        }
        self.entries = merged.clone();

        let payload = AstSummaryDiskCacheFile {
            schema_version: AST_SUMMARY_CACHE_SCHEMA_VERSION,
            extractor_fingerprint: AST_EXTRACTOR_FINGERPRINT.to_string(),
            entries: merged,
        };
        if let Ok(bytes) = serde_json::to_vec(&payload) {
            let _ = write_bytes_atomically(&self.path, &bytes);
        }
        let _ = lock_file.unlock();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn write_bytes_atomically(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".ast_summary_cache.{}.{}.tmp", std::process::id(), counter);
    let tmp_path = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from(&tmp_name), |p| p.join(&tmp_name));

    if let Err(err) = std::fs::write(&tmp_path, bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, dest) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
#[path = "disk_cache_tests.rs"]
mod tests;
