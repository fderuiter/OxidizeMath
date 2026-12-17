use super::*;

/// Decodes, inflates (capped at 32,768 bytes), and structurally validates a `#ws=<base64url>` value.
pub fn decode_workspace_share_param(
    raw_b64: &str,
) -> Result<WorkspaceShareParams, crate::GuiError> {
    let trimmed = raw_b64.trim();
    if trimmed.is_empty() {
        return Err("Shared URL contains an empty 'ws' parameter".into());
    }
    let compressed = base64url::decode(trimmed, MAX_URL_FRAGMENT_BYTES)?;
    let json_str = inflate_bounded_deflate(&compressed)?;
    let cleaned = plot_workbench::export::strip_utf8_bom(&json_str);
    validate_json_streaming_with_bounds(cleaned, WORKSPACE_URL_JSON_BOUNDS)?;

    let wire: WireWorkspaceEnvelope = serde_json::from_str(cleaned)
        .map_err(|e| format!("Invalid workspace URL envelope: {e}"))?;
    if wire.v != WORKSPACE_SHARE_SCHEMA_VERSION {
        return Err(format!(
            "Unsupported workspace URL schema version '{}' (expected {})",
            wire.v, WORKSPACE_SHARE_SCHEMA_VERSION
        )
        .into());
    }
    let panes = decode_wire_panes(wire.panes)?;
    let compare_sync = if wire.layout == ViewportLayout::Single {
        ComparisonSyncConfig::default()
    } else {
        wire.compare_sync
    };
    let mut params = WorkspaceShareParams {
        layout: wire.layout,
        split_ratio: wire.split_ratio,
        quad_split_ratios: wire.quad_split_ratios,
        focused_pane: wire.focused_pane,
        compare_sync,
        panes,
        links: wire.links,
    };
    validate_workspace_params_invariants(&params)?;
    params.split_ratio = params.split_ratio.clamp(0.20, 0.80);
    params.quad_split_ratios = (
        params.quad_split_ratios.0.clamp(0.20, 0.80),
        params.quad_split_ratios.1.clamp(0.20, 0.80),
    );
    Ok(params)
}
