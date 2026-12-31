use super::{
    DebtSources, FileMetrics, ReportMode, certificate, evaluate_integrity_gates,
    load_suite_and_debt_configs_strict, print_dashboard, trust,
};
use std::path::Path;

/// Execution options for [`run_report_in_dir_with_options`].
#[derive(Clone, Copy, Debug)]
pub struct ReportRunOptions<'a> {
    pub mode: ReportMode,
    pub output_report_path: Option<&'a Path>,
    pub update_trust: bool,
    pub allow_local_dev: bool,
}

pub fn run_report_in_dir_with_options(
    ws_root: &Path,
    native_cov_pct: f64,
    wasm_cov_pct: f64,
    m: &FileMetrics,
    debt: &DebtSources<'_>,
    options: ReportRunOptions<'_>,
) -> bool {
    let wl = crate::manifest_cache::resolve_workspace_path_from(
        ws_root,
        crate::whitelist::WHITELIST_FILE_NAME,
    );
    let (config, debt_caps) = match load_suite_and_debt_configs_strict(Some(wl.as_path())) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("[!] {err}");
            return false;
        }
    };
    let mut combined_extra: Vec<String> = debt.extra_debt.to_vec();
    if let Some(cfg) = &debt_caps {
        combined_extra.extend(crate::whitelist::debt::evaluate_opt_out_caps(
            cfg,
            &m.opt_outs,
            &m.opted_out_prod_funcs,
        ));
        combined_extra.extend(crate::whitelist::debt::evaluate_alloc_ok_caps(
            cfg,
            &m.alloc_ok_prod_funcs,
        ));
    }
    let merged_debt = DebtSources {
        extra_debt: &combined_extra,
        ..*debt
    };
    let eval = evaluate_integrity_gates(native_cov_pct, wasm_cov_pct, m, &merged_debt, &config);
    print_dashboard(&eval);
    if !eval.report.passed
        || !trust::verify_or_update_declarative_trust_in_dir(
            ws_root,
            &eval.report,
            options.update_trust,
        )
    {
        return false;
    }
    let resolved_output = resolve_output_path(ws_root, options.mode, options.output_report_path);
    if let Some(output_path) = resolved_output
        && let Err(err) = certificate::write_certificate_only_with_mode(
            &eval.report,
            &output_path,
            options.allow_local_dev,
        )
    {
        eprintln!("[!] {err}");
        return false;
    }
    true
}

fn resolve_output_path(
    ws_root: &Path,
    mode: ReportMode,
    output_report_path: Option<&Path>,
) -> Option<std::path::PathBuf> {
    output_report_path
        .map(|p| {
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                crate::manifest_cache::resolve_workspace_path_from(ws_root, &p.to_string_lossy())
            }
        })
        .or_else(|| {
            (mode == ReportMode::Write).then(|| {
                crate::manifest_cache::resolve_workspace_path_from(
                    ws_root,
                    trust::DEFAULT_OUTPUT_REPORT_REL,
                )
            })
        })
}
