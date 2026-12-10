//! Extensible adapter registry allowing workbench crates to supply cloning, memory accounting,
//! and export formatters for opaque `StateSnapshot::structured_data` payloads without coupling
//! `gui_framework` to concrete domain tab structs.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::StateSnapshot;
use crate::framework::ExportTable;
use std::any::Any;

/// Callback extracting 2D `(series_name, points)` export datasets for a snapshot payload.
pub type SnapshotDatasetExporter = fn(&dyn Any) -> Option<Vec<(String, Vec<[f64; 2]>)>>;

/// Registered adapter for a concrete `StateSnapshot::structured_data` payload type.
#[derive(Clone, Copy)]
pub struct SnapshotAdapter {
    /// Clones a recognized structured payload, returning `None` for unrecognized types.
    pub clone_data: fn(&dyn Any) -> Option<Box<dyn Any + Send>>,
    /// Estimates heap bytes for a recognized structured payload, returning `None` if unrecognized.
    pub estimate_bytes: fn(&dyn Any) -> Option<usize>,
    /// Extracts 2D `(series_name, points)` export datasets for a recognized payload.
    pub export_datasets: SnapshotDatasetExporter,
    /// Builds a structured metrics [`ExportTable`] for a recognized snapshot payload.
    pub export_metrics_table: fn(&StateSnapshot) -> Option<ExportTable>,
}

inventory::collect!(SnapshotAdapter);

/// Clones `structured_data` through the first matching registered [`SnapshotAdapter`].
#[must_use]
pub fn clone_structured_data(any: &dyn Any) -> Option<Box<dyn Any + Send>> {
    for adapter in inventory::iter::<SnapshotAdapter> {
        if let Some(cloned) = (adapter.clone_data)(any) {
            return Some(cloned);
        }
    }
    None
}

/// Estimates heap bytes for `structured_data` through the first matching [`SnapshotAdapter`].
#[must_use]
pub fn estimate_structured_bytes(any: &dyn Any) -> usize {
    for adapter in inventory::iter::<SnapshotAdapter> {
        if let Some(bytes) = (adapter.estimate_bytes)(any) {
            return bytes;
        }
    }
    256
}

/// Extracts export datasets for `structured_data` through the first matching [`SnapshotAdapter`].
#[must_use]
pub fn export_structured_datasets(any: &dyn Any) -> Option<Vec<(String, Vec<[f64; 2]>)>> {
    for adapter in inventory::iter::<SnapshotAdapter> {
        if let Some(datasets) = (adapter.export_datasets)(any) {
            return Some(datasets);
        }
    }
    None
}

/// Extracts a metrics [`ExportTable`] for `snapshot` through the first matching [`SnapshotAdapter`].
#[must_use]
pub fn export_structured_metrics_table(snapshot: &StateSnapshot) -> Option<ExportTable> {
    for adapter in inventory::iter::<SnapshotAdapter> {
        if let Some(table) = (adapter.export_metrics_table)(snapshot) {
            return Some(table);
        }
    }
    None
}
