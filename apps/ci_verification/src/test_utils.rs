use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static TEMP_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Creates a unique temporary directory under `std::env::temp_dir()`.
pub(crate) fn create_temp_test_dir(prefix: &str) -> PathBuf {
    let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// RAII temporary directory removed automatically on drop.
pub(crate) struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    /// Allocates and creates a fresh temporary directory with `prefix`.
    pub(crate) fn new(prefix: &str) -> Self {
        Self {
            path: create_temp_test_dir(prefix),
        }
    }
}

impl Deref for TempTestDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl AsRef<Path> for TempTestDir {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
