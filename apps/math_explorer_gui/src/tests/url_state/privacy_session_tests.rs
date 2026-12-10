//! Acceptance tests verifying clinical URL privacy (`UrlSyncController` writes zero patient rows
//! into `location.hash` on 40-patient and 250-patient cohorts) and `SimulationFramework::save_state`
//! session round-trip across all six data-bearing tools.

#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use crate::framework::InteractiveToolExt;
use crate::framework::{InteractiveTool, SimulationFramework};

fn build_survival_cohort_csv(n_patients: usize) -> String {
    let mut csv = String::from("time,event,arm\n");
    for i in 0..n_patients {
        let arm = i % 2;
        let time = 10.0 + (i as f64) * 1.5;
        let event = usize::from(i % 3 != 0);
        csv.push_str(&format!("{time:.1},{event},{arm}\n"));
    }
    csv
}

fn build_composite_cohort_csv(n_patients: usize) -> String {
    let mut csv = String::from("Arm,Survival,Hosp,QoL\n");
    for i in 0..n_patients {
        let arm = if i % 2 == 0 { "Treatment" } else { "Control" };
        let surv = 400 + (i * 7);
        let hosp = i % 4;
        let qol = 55 + (i % 35);
        csv.push_str(&format!("{arm},{surv},{hosp},{qol}\n"));
    }
    csv
}

fn build_stress_cohort_csv(n_patients: usize) -> String {
    let mut csv = String::from("arm,fatal_time,fatal_event,nonfatal_time,nonfatal_event\n");
    for i in 0..n_patients {
        let arm = if i % 2 == 0 { "treatment" } else { "control" };
        let ft = 2.0 + (i as f64) * 0.1;
        let fe = usize::from(i % 4 == 0);
        let nft = 1.0 + (i as f64) * 0.05;
        let nfe = usize::from(i % 2 == 0);
        csv.push_str(&format!("{arm},{ft:.2},{fe},{nft:.2},{nfe}\n"));
    }
    csv
}

fn flush_url_sync_fragment(fw: &SimulationFramework, tool_id: &'static str) -> String {
    let mut sync = UrlSyncController::default();
    let baseline = UrlStateSignature::default();
    let sig = UrlStateSignature {
        selected_tab: 0,
        active_tool_id: Some(tool_id),
        state_revision: fw.url_state_revision().wrapping_add(1),
        ..UrlStateSignature::default()
    };
    let _ = sync.poll_at_millis(baseline, false, 0, URL_SYNC_DEBOUNCE_MS, || {
        fw.encode_share_fragment_for_tab("clinical_trials")
            .map_err(|e| e.to_string())
    });
    let _ = sync.poll_at_millis(sig, false, 10, URL_SYNC_DEBOUNCE_MS, || {
        fw.encode_share_fragment_for_tab("clinical_trials")
            .map_err(|e| e.to_string())
    });
    let _ = sync.poll_at_millis(
        sig,
        false,
        10 + URL_SYNC_DEBOUNCE_MS + 10,
        URL_SYNC_DEBOUNCE_MS,
        || {
            fw.encode_share_fragment_for_tab("clinical_trials")
                .map_err(|e| e.to_string())
        },
    );
    sync.last_synced_fragment()
        .expect("UrlSyncController must flush fragment")
        .to_string()
}

fn assert_fragment_has_zero_patient_rows(frag: &str, tool_id: &str, markers: &[&str]) {
    assert!(
        frag.len() <= MAX_URL_FRAGMENT_BYTES,
        "{tool_id} fragment exceeded budget"
    );
    let parsed = parse_share_location(frag, "")
        .expect("valid fragment")
        .expect("present");
    let decoded = parsed.state_json.unwrap_or_default();
    assert!(
        decoded.len() <= MAX_DECODED_URL_STATE_BYTES,
        "{tool_id} decoded URL preset exceeded 4 KiB ({} B)",
        decoded.len()
    );
    for marker in markers {
        assert!(
            !decoded.contains(marker),
            "{tool_id} URL payload leaked patient row marker '{marker}': {decoded}"
        );
    }
}

fn roundtrip_framework_session(
    domain: &str,
    tool_id: &str,
    tool: Box<dyn InteractiveTool>,
    expected_marker: &str,
) {
    let mut fw = SimulationFramework::new(domain);
    assert!(fw.select_tool_by_name(tool_id));
    fw.active_tool = Some(tool);
    let saved = fw.save_state().expect("framework session serializes");
    assert!(
        saved.contains(expected_marker),
        "{tool_id} session JSON missing '{expected_marker}'"
    );
    let mut restored = SimulationFramework::new(domain);
    restored.load_state(&saved);
    let restored_tool_state = restored
        .active_tool
        .as_ref()
        .expect("restored active tool")
        .save_state()
        .expect("restored tool serializes");
    assert!(
        restored_tool_state.contains(expected_marker),
        "{tool_id} restored tool lost '{expected_marker}'"
    );
}

#[test]
fn test_url_sync_writes_zero_patient_rows_for_40_and_250_patient_clinical_cohorts() {
    use crate::tabs::clinical_trials::composite_win_ratio::WinRatioTool;
    use crate::tabs::clinical_trials::survival::SurvivalAnalysisTool;
    use crate::tabs::clinical_trials::win_ratio::WinRatioStressTesterTool;
    use crate::tabs::clinical_trials::win_ratio_workbench::WinRatioWorkbenchTool;

    crate::test_isolation::reset_thread_local_gui_mocks();
    for n_patients in [40usize, 250usize] {
        let mut fw = SimulationFramework::new("clinical_trials");
        assert!(fw.select_tool_by_name("SurvivalAnalysisTool"));
        let mut surv = SurvivalAnalysisTool::default();
        surv.import_cohort_str(&build_survival_cohort_csv(n_patients))
            .unwrap();
        fw.active_tool = Some(Box::new(surv));
        let frag = flush_url_sync_fragment(&fw, "SurvivalAnalysisTool");
        assert_fragment_has_zero_patient_rows(
            &frag,
            "SurvivalAnalysisTool",
            &["time,event,arm", "25.0,1,0"],
        );

        let comp_csv = build_composite_cohort_csv(n_patients);
        let mut fw = SimulationFramework::new("clinical_trials");
        assert!(fw.select_tool_by_name("WinRatioWorkbenchTool"));
        let mut wb = WinRatioWorkbenchTool::default();
        wb.cohort_text = comp_csv.clone();
        wb.recalculate();
        fw.active_tool = Some(Box::new(wb));
        let frag = flush_url_sync_fragment(&fw, "WinRatioWorkbenchTool");
        assert_fragment_has_zero_patient_rows(
            &frag,
            "WinRatioWorkbenchTool",
            &["cohort_text", "Treatment,400"],
        );

        let mut fw = SimulationFramework::new("clinical_trials");
        assert!(fw.select_tool_by_name("WinRatioTool"));
        let mut wr = WinRatioTool::default();
        wr.import_cohort_str(&comp_csv).unwrap();
        fw.active_tool = Some(Box::new(wr));
        let frag = flush_url_sync_fragment(&fw, "WinRatioTool");
        assert_fragment_has_zero_patient_rows(
            &frag,
            "WinRatioTool",
            &["cohort_text", "Treatment,400"],
        );

        let mut fw = SimulationFramework::new("clinical_trials");
        assert!(fw.select_tool_by_name("WinRatioStressTesterTool"));
        let mut st = WinRatioStressTesterTool::default();
        st.apply_cohort_content("trial.csv", &build_stress_cohort_csv(n_patients))
            .unwrap();
        fw.active_tool = Some(Box::new(st));
        let frag = flush_url_sync_fragment(&fw, "WinRatioStressTesterTool");
        assert_fragment_has_zero_patient_rows(
            &frag,
            "WinRatioStressTesterTool",
            &["trial.csv", "fatal_time"],
        );
    }
}

#[test]
fn test_framework_save_state_roundtrips_calibrated_cohorts_and_datasets_across_all_six_tools() {
    use crate::tabs::battery_degradation::capacity_fade::CapacityFadeTool;
    use crate::tabs::clinical_trials::composite_win_ratio::WinRatioTool;
    use crate::tabs::clinical_trials::survival::SurvivalAnalysisTool;
    use crate::tabs::clinical_trials::win_ratio::WinRatioStressTesterTool;
    use crate::tabs::clinical_trials::win_ratio_workbench::WinRatioWorkbenchTool;
    use crate::tabs::financial_math::portfolio_workbench::PortfolioCopulaWorkbenchTool;

    let mut surv = SurvivalAnalysisTool::default();
    surv.import_cohort_str(&build_survival_cohort_csv(40))
        .unwrap();
    roundtrip_framework_session(
        "clinical_trials",
        "SurvivalAnalysisTool",
        Box::new(surv),
        "68.5,0,1",
    );

    let comp_csv = build_composite_cohort_csv(40);
    let mut wb = WinRatioWorkbenchTool::default();
    wb.cohort_text = comp_csv.clone();
    wb.recalculate();
    roundtrip_framework_session(
        "clinical_trials",
        "WinRatioWorkbenchTool",
        Box::new(wb),
        "Treatment,400,0,55",
    );

    let mut wr = WinRatioTool::default();
    wr.import_cohort_str(&comp_csv).unwrap();
    roundtrip_framework_session(
        "clinical_trials",
        "WinRatioTool",
        Box::new(wr),
        "Treatment,400,0,55",
    );

    let mut st = WinRatioStressTesterTool::default();
    st.apply_cohort_content("trial.csv", &build_stress_cohort_csv(40))
        .unwrap();
    roundtrip_framework_session(
        "clinical_trials",
        "WinRatioStressTesterTool",
        Box::new(st),
        "trial.csv",
    );

    let mut port = PortfolioCopulaWorkbenchTool::default();
    let port_csv = "A,B\n0.02,-0.01\n-0.03,0.015\n0.01,0.005\n-0.02,-0.015\n0.012,0.008\n";
    port.import_return_series_str("desk.csv", port_csv).unwrap();
    roundtrip_framework_session(
        "financial_math",
        "PortfolioCopulaWorkbenchTool",
        Box::new(port),
        "desk.csv",
    );

    let mut bat = CapacityFadeTool::default();
    let lab_csv = "cycles,soh\n0,1.00\n200,0.96\n500,0.91\n1000,0.84\n1500,0.78\n";
    bat.import_calibration_csv("lab.csv", lab_csv).unwrap();
    roundtrip_framework_session(
        "battery_degradation",
        "CapacityFadeTool",
        Box::new(bat),
        "lab.csv",
    );
}
