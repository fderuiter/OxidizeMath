//! Full-registry audit tests verifying 100% `state_revision` coverage across stateful tools.

use crate::app::state_history::AppStateFingerprint;
use crate::app::MathExplorerApp;
use crate::framework::InteractiveToolExt;
use crate::framework::ToolMetadata;

#[test]
fn test_all_registered_stateful_tools_report_nonzero_state_revision() {
    let mut checked = 0usize;
    let mut untracked = Vec::new();
    for meta in inventory::iter::<ToolMetadata> {
        let mut tool = (meta.build)();
        if let Some(saved) = tool.save_state() {
            checked += 1;
            if tool.state_revision() == 0 {
                untracked.push(meta.id);
                continue;
            }
            tool.load_state(&saved);
            if tool.state_revision() == 0 {
                untracked.push(meta.id);
            }
        }
    }
    assert!(
        checked > 0,
        "expected registered stateful InteractiveTool implementations"
    );
    assert!(
        untracked.is_empty(),
        "stateful InteractiveTool implementations still returning state_revision() == 0: {untracked:?}"
    );
}

#[test]
fn test_app_state_fingerprint_tracks_all_registered_tabs_without_fallback() {
    let mut app = MathExplorerApp::default();
    assert!(
        !app.tabs.is_empty(),
        "expected registered ExplorerTab entries"
    );
    for idx in 0..app.tabs.len() {
        app.selected_tab = idx;
        let fp = AppStateFingerprint::capture(&app);
        assert!(
            fp.all_revisions_tracked,
            "tab #{} ({}) returned state_revision() == 0 in AppStateFingerprint",
            idx,
            app.tabs[idx].name()
        );
        assert!(
            app.tabs[idx].state_revision() > 0,
            "tab #{} ({}) returned state_revision() == 0",
            idx,
            app.tabs[idx].name()
        );
    }
}
