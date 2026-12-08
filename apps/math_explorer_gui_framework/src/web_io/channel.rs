//! Non-blocking single-slot `mpsc::Receiver<T>` wrapper for native and WebAssembly file dialogs.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

use super::{
    spawn_open_file_dialog, spawn_save_as_file_dialog, spawn_save_binary_file_dialog,
    spawn_save_direct_file, DirectSaveConfig, OpenDialogConfig, SaveAsDialogConfig,
};

/// Single-slot non-blocking channel for an in-flight file dialog or async I/O operation.
///
/// Replaces boilerplate `Option<mpsc::Receiver<...>>` fields across GUI tabs and managers.
/// Polling automatically clears the slot when a value arrives or the sender disconnects
/// (for example, when the user cancels a native `rfd` or browser file picker).
#[derive(Debug)]
pub struct FileDialogChannel<T> {
    rx: Option<Receiver<T>>,
}

impl<T> Default for FileDialogChannel<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FileDialogChannel<T> {
    /// Creates an idle channel with no in-flight operation.
    #[must_use]
    pub const fn new() -> Self {
        Self { rx: None }
    }

    /// Returns `true` when an async file dialog or I/O task is currently in flight.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.rx.is_some()
    }

    /// Allocates a fresh channel, stores the receiver, and returns the sender.
    #[must_use]
    pub fn start(&mut self) -> Sender<T> {
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        tx
    }

    /// Replaces the tracked receiver directly.
    pub fn set_receiver(&mut self, rx: Receiver<T>) {
        self.rx = Some(rx);
    }

    /// Discards any pending receiver without blocking.
    pub fn clear(&mut self) {
        self.rx = None;
    }

    /// Non-blockingly polls for a completed payload.
    ///
    /// Clears the internal receiver when a value is delivered or when the sender disconnects.
    pub fn poll(&mut self) -> Option<T> {
        let outcome = match self.rx.as_ref()?.try_recv() {
            Ok(val) => Some(val),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => None,
        };
        self.rx = None;
        outcome
    }

    /// Non-blockingly polls for a completed payload, returning `Some(Err(()))` if cancelled.
    pub fn poll_outcome(&mut self) -> Option<Result<T, ()>> {
        let outcome = match self.rx.as_ref()?.try_recv() {
            Ok(val) => Ok(val),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(()),
        };
        self.rx = None;
        Some(outcome)
    }
}

impl<P: Send + 'static> FileDialogChannel<Result<(P, String), String>> {
    /// Spawns a non-blocking open-file dialog and tracks its receiver in this channel.
    pub fn spawn_open<F>(&mut self, config: OpenDialogConfig, map_path: F)
    where
        F: FnOnce(PathBuf) -> P + Send + 'static,
    {
        let tx = self.start();
        spawn_open_file_dialog(tx, config, map_path);
    }
}

impl<P: Send + 'static> FileDialogChannel<Result<P, String>> {
    /// Spawns a non-blocking save-as dialog and tracks its receiver in this channel.
    pub fn spawn_save_as<F>(
        &mut self,
        config: SaveAsDialogConfig,
        default_filename: &str,
        content: String,
        map_path: F,
    ) where
        F: FnOnce(PathBuf, &str) -> P + Send + 'static,
    {
        let tx = self.start();
        spawn_save_as_file_dialog(tx, config, default_filename, content, map_path);
    }
}

impl FileDialogChannel<Result<PathBuf, String>> {
    /// Spawns a non-blocking direct save to `path` and tracks its receiver in this channel.
    pub fn spawn_save_direct(&mut self, config: DirectSaveConfig, path: PathBuf, content: String) {
        let tx = self.start();
        spawn_save_direct_file(tx, config, path, content);
    }

    /// Spawns a non-blocking binary save-as dialog and tracks its receiver in this channel.
    pub fn spawn_save_binary(
        &mut self,
        config: SaveAsDialogConfig,
        default_filename: &str,
        bytes: Vec<u8>,
    ) {
        let tx = self.start();
        spawn_save_binary_file_dialog(tx, config, default_filename, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_delivers_payload_and_clears() {
        let mut ch: FileDialogChannel<Result<String, String>> = FileDialogChannel::new();
        assert!(!ch.is_pending());
        assert!(ch.poll().is_none());

        let tx = ch.start();
        assert!(ch.is_pending());
        assert!(ch.poll().is_none());

        tx.send(Ok("saved.json".to_string())).unwrap();
        assert_eq!(ch.poll(), Some(Ok("saved.json".to_string())));
        assert!(!ch.is_pending());
        assert!(ch.poll().is_none());
    }

    #[test]
    fn channel_clears_on_disconnect_and_reports_cancellation() {
        let mut ch: FileDialogChannel<String> = FileDialogChannel::default();
        let tx = ch.start();
        assert!(ch.is_pending());
        drop(tx);
        assert_eq!(ch.poll_outcome(), Some(Err(())));
        assert!(!ch.is_pending());
    }
}
