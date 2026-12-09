//! Native-only persistent disk cache for [`FileAstSummary`] records keyed by normalized path,
//! schema version, and deterministic SHA-256 content hash.

use super::proof_digest::sha256_hex;
use super::summary::FileAstSummary;
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

/// Current on-disk JSON schema version for cached [`FileAstSummary`] records.
pub(crate) const AST_SUMMARY_CACHE_SCHEMA_VERSION: u32 = 1;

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
    /// Normalized file path keys mapped to hashed summary records.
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

/// Lazy-loaded native disk cache backing [`super::AstCache`] summary lookups and atomic writes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct SummaryDiskCache {
    path: PathBuf,
    loaded: bool,
    dirty: bool,
    entries: BTreeMap<String, DiskSummaryRecord>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SummaryDiskCache {
    /// Creates an unloaded disk cache targeting `path`.
    pub(crate) fn unloaded(path: PathBuf) -> Self {
        Self {
            path,
            loaded: false,
            dirty: false,
            entries: BTreeMap::new(),
        }
    }

    /// Loads existing valid cache entries from disk once, safely ignoring missing, corrupt,
    /// or schema-mismatched cache files.
    pub(crate) fn ensure_loaded(&mut self) {
        if self.loaded {
            return;
        }
        self.loaded = true;
        let Ok(raw) = std::fs::read_to_string(&self.path) else {
            return;
        };
        let Ok(parsed) = serde_json::from_str::<AstSummaryDiskCacheFile>(&raw) else {
            return;
        };
        if parsed.schema_version != AST_SUMMARY_CACHE_SCHEMA_VERSION {
            return;
        }
        self.entries = parsed.entries;
    }

    /// Looks up a cached [`FileAstSummary`] matching both `key` and `content_hash`.
    pub(crate) fn lookup(&self, key: &str, content_hash: &str) -> Option<FileAstSummary> {
        self.entries
            .get(key)
            .filter(|rec| rec.content_hash == content_hash)
            .map(|rec| rec.summary.clone())
    }

    /// Records or updates a summary entry in memory and marks the disk cache dirty.
    pub(crate) fn record(&mut self, key: String, content_hash: String, summary: FileAstSummary) {
        if let Some(existing) = self.entries.get(&key)
            && existing.content_hash == content_hash
            && existing.summary == summary
        {
            return;
        }
        self.entries.insert(
            key,
            DiskSummaryRecord {
                content_hash,
                summary,
            },
        );
        self.dirty = true;
    }

    /// Atomically persists dirty cache entries to disk via a sibling temporary file and rename.
    pub(crate) fn flush(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let payload = AstSummaryDiskCacheFile {
            schema_version: AST_SUMMARY_CACHE_SCHEMA_VERSION,
            entries: self.entries.clone(),
        };
        let Ok(bytes) = serde_json::to_vec(&payload) else {
            return;
        };
        let _ = write_bytes_atomically(&self.path, &bytes);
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
