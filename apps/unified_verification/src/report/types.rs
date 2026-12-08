use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReportMode {
    #[default]
    Check,
    Write,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegrityReport {
    pub native_execution_coverage_pct: f64,
    pub wasm_path_coverage_pct: f64,
    pub total_assertion_density: f64,
    pub verified_modules_density: f64,
    pub unverified_modules_density: f64,
    pub total_production_assertion_density: f64,
    pub verified_production_assertion_density: f64,
    pub test_assertion_density: f64,
    pub passed: bool,
    #[serde(default)]
    pub certified_solvers: usize,
    #[serde(default)]
    pub max_interval_width: f64,
    #[serde(default)]
    pub tier_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub interval_bounds: BTreeMap<String, [f64; 2]>,
    #[serde(default)]
    pub lean4_proof_digests: BTreeMap<String, String>,
    #[serde(default)]
    pub lean4_proof_bindings:
        BTreeMap<String, oxidize_traceability::traceability::LeanProofBinding>,
}

#[derive(Clone, Debug, Default)]
pub struct FileMetrics {
    pub wasm_paths: usize,
    pub wasm_covered: usize,
    pub total_funcs: f64,
    pub total_asserts: f64,
    pub verified_funcs: f64,
    pub verified_asserts: f64,
    pub unverified_funcs: f64,
    pub unverified_asserts: f64,
    pub prod_funcs: f64,
    pub prod_asserts: f64,
    pub verified_prod_funcs: f64,
    pub verified_prod_asserts: f64,
    pub test_funcs: f64,
    pub test_asserts: f64,
    pub opt_outs: Vec<(String, String)>,
    pub opted_out_prod_funcs: Vec<(String, String, usize)>,
    pub legacy_funcs: Vec<(String, String)>,
}

pub struct DebtSources<'a> {
    pub unverified_crates: &'a [String],
    pub file_length_debt: &'a [String],
    pub entropy_debt: &'a [String],
    pub extra_debt: &'a [String],
}

pub struct GateEvaluation {
    pub report: IntegrityReport,
    pub unauthorized_debt: Vec<String>,
    pub gate_errors: Vec<String>,
    pub authorized_opt_outs: usize,
    pub authorized_unverified_crates: usize,
}
