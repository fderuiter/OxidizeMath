#![doc = include_str!("../README.md")]
/// Headless polyphonic PCM audio synthesis and RIFF `WAVE` (`PCM16` stereo) encoding.
pub mod audio;
/// Discrete 2D grid boundary-condition index resolvers.
pub mod boundary;
/// Headless CSV/JSON escaping, bounded delimited parsing, typed tables, capabilities, and code artifacts.
pub mod export;
/// Zero-allocation interior/boundary split iteration helpers for 2D grids.
pub mod iteration;
/// 3D triangle mesh primitives and OBJ, PLY, STL, and Gaussian-splat exporters.
pub mod mesh;
/// Deterministic `ChaCha8Rng` random-number generator enforcing the No-Entropy policy.
pub mod rng;
/// Headless WebGPU `@compute` WGSL pulse/extraction kernels and dispatch specs.
pub mod webgpu;

#[cfg(not(target_arch = "wasm32"))]
fn is_module_in_registry_links(registry_content: &str, module_name: &str) -> bool {
    let mut in_links = false;
    for raw_line in registry_content.lines() {
        let line = workspace_manifest::strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_links = line == "[links]";
            continue;
        }
        if in_links && let Some((raw_key, raw_val)) = line.split_once('=') {
            let key =
                workspace_manifest::unquote_str_slice(raw_key).unwrap_or_else(|| raw_key.trim());
            if key == module_name {
                return workspace_manifest::unquote_str_slice(raw_val).is_some();
            }
        }
    }
    false
}

/// Returns `true` when `module_name` is registered under `[links]` in workspace `traceability.toml`.
///
/// On native targets this reads `traceability.toml` from disk at runtime without requiring a build
/// script or parser dependencies. On `wasm32` targets (which lack a host filesystem), this checks
/// that `module_name` is non-empty; full `wasm32` embedded registry verification lives in
/// `oxidize_traceability`.
#[must_use]
pub fn verify_module_registered(module_name: &str) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut content = std::fs::read_to_string("traceability.toml").unwrap_or_default();
        if content.is_empty()
            && let Some(root) = std::env::current_dir()
                .ok()
                .and_then(|cwd| workspace_manifest::find_workspace_root(&cwd))
        {
            content = std::fs::read_to_string(root.join("traceability.toml")).unwrap_or_default();
        }
        is_module_in_registry_links(&content, module_name)
    }
    #[cfg(target_arch = "wasm32")]
    {
        !module_name.trim().is_empty()
    }
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod verify_module_tests {
    use super::verify_module_registered;

    #[test]
    fn test_verify_module_registered_reads_workspace_registry() {
        assert!(verify_module_registered("pure_math"));
        assert!(verify_module_registered("math_commons"));
        #[cfg(not(target_arch = "wasm32"))]
        assert!(!verify_module_registered("unregistered_module_xyz"));
    }
}
