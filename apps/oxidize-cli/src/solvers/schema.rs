//! Static parameter schema descriptors for `oxidize-cli describe --solver <id>`.

use crate::solvers::{SolverDescriptor, solver_catalog};
use serde::Serialize;

/// Descriptor for a single accepted solver input parameter.
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct SolverParamSchema {
    pub(crate) name: &'static str,
    #[serde(rename = "type")]
    pub(crate) param_type: &'static str,
    pub(crate) default: &'static str,
    pub(crate) description: &'static str,
}

/// Complete schema returned by `oxidize-cli describe --solver <id>`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct SolverSchema {
    pub(crate) id: &'static str,
    pub(crate) tier: &'static str,
    pub(crate) crate_name: &'static str,
    pub(crate) required_feature: Option<&'static str>,
    pub(crate) available: bool,
    pub(crate) outputs: &'static str,
    pub(crate) description: &'static str,
    pub(crate) parameters: &'static [SolverParamSchema],
    pub(crate) example_json: String,
}

const fn p(
    name: &'static str,
    param_type: &'static str,
    default: &'static str,
    description: &'static str,
) -> SolverParamSchema {
    SolverParamSchema {
        name,
        param_type,
        default,
        description,
    }
}

const LINALG_LU_PARAMS: &[SolverParamSchema] = &[
    p("matrix", "f64[]", "[2, 1, 5, 3]", "Row-major n*n matrix A"),
    p(
        "rhs",
        "f64[]",
        "[3, 8]",
        "Right-hand-side vector b of length n",
    ),
    p("tolerance", "f64", "1e-9", "Pivot singularity tolerance"),
];

const OPT_LINEAR_FIT_PARAMS: &[SolverParamSchema] = &[
    p(
        "points",
        "[f64; 2][]",
        "[[0,1],[1,3],[2,5],[3,7]]",
        "Sample (x, y) data points",
    ),
    p("degree", "usize", "1", "Polynomial degree (1 = linear)"),
];

const DIFFEQ_RK4_PARAMS: &[SolverParamSchema] = &[
    p("omega", "f64", "1.0", "Angular frequency"),
    p("x0", "f64", "1.0", "Initial position"),
    p("v0", "f64", "0.0", "Initial velocity"),
    p("dt", "f64", "0.01", "Positive integration time step"),
    p("steps", "usize", "100", "Number of RK4 steps"),
];

const PDE_HEAT_1D_PARAMS: &[SolverParamSchema] = &[
    p("grid_size", "usize", "32", "Spatial grid points (>= 4)"),
    p("diffusivity", "f64", "0.1", "Thermal diffusivity alpha"),
    p("dt", "f64", "0.01", "Time step size"),
    p("dx", "f64", "0.1", "Spatial grid spacing"),
    p("steps", "usize", "20", "Number of Crank-Nicolson steps"),
];

const SPECTRAL_FFT_PARAMS: &[SolverParamSchema] = &[p(
    "values",
    "f64[]",
    "[1,0,-1,0,1,0,-1,0]",
    "Real signal samples (power-of-two length >= 2)",
)];

const SYMBOLIC_POLY_PARAMS: &[SolverParamSchema] = &[
    p(
        "coefficients",
        "f64[]",
        "[1, 2, 3]",
        "Ascending polynomial coefficients c_0 + c_1*x + ...",
    ),
    p("x", "f64", "2.0", "Evaluation point"),
];

const PROB_BETA_BINOMIAL_PARAMS: &[SolverParamSchema] = &[
    p(
        "alpha",
        "f64",
        "1.0",
        "Prior Beta shape parameter alpha > 0",
    ),
    p("beta", "f64", "1.0", "Prior Beta shape parameter beta > 0"),
    p("successes", "u64", "7", "Observed Binomial successes k"),
    p("trials", "u64", "10", "Observed Binomial trials n >= k"),
    p(
        "credible_level",
        "f64",
        "0.95",
        "Equal-tailed credible mass in (0, 1)",
    ),
    p(
        "grid_points",
        "usize",
        "21",
        "Posterior PDF evaluation points in [0, 1]",
    ),
];

const PHYSICS_CG_PARAMS: &[SolverParamSchema] = &[
    p("j1", "f64", "1.5", "First angular momentum j1"),
    p("m1", "f64", "-0.5", "First projection m1"),
    p("j2", "f64", "1.0", "Second angular momentum j2"),
    p("m2", "f64", "1.0", "Second projection m2"),
    p("j", "f64", "2.5", "Coupled angular momentum J"),
    p("m", "f64", "0.5", "Coupled projection M"),
];

const BIOLOGY_HH_PARAMS: &[SolverParamSchema] = &[
    p("v0", "f64", "-65.0", "Initial membrane potential (mV)"),
    p(
        "current",
        "f64",
        "10.0",
        "Injected stimulus current (uA/cm^2)",
    ),
    p("dt", "f64", "0.01", "Integration step (ms)"),
    p("steps", "usize", "250", "Number of integration steps"),
];

const EPIDEMIOLOGY_SIR_PARAMS: &[SolverParamSchema] = &[
    p("population", "f64", "1000.0", "Total population N"),
    p("i0", "f64", "10.0", "Initial infected count"),
    p("beta", "f64", "0.5", "Transmission rate"),
    p("gamma", "f64", "0.1", "Recovery rate"),
    p("dt", "f64", "0.1", "Integration time step"),
    p("steps", "usize", "100", "Number of integration steps"),
];

const CS_ISOSURFACE_PARAMS: &[SolverParamSchema] = &[
    p("dim", "usize", "16", "Cubic voxel grid dimension (6..=64)"),
    p("major_radius", "f32", "2.0", "Torus major radius R"),
    p("minor_radius", "f32", "0.8", "Torus minor radius r"),
];

const ENGINEERING_UART_PARAMS: &[SolverParamSchema] = &[p(
    "baud_rate",
    "u32",
    "115200",
    "UART line baud rate (bits/sec)",
)];

const AI_TRANSFORMER_PARAMS: &[SolverParamSchema] = &[
    p("seq_len", "usize", "4", "Input sequence length (1..=64)"),
    p(
        "d_model",
        "usize",
        "8",
        "Model embedding dimension (2..=128)",
    ),
    p("heads", "usize", "2", "Number of attention heads"),
];

const ANALYTICS_GLICKO2_PARAMS: &[SolverParamSchema] = &[
    p("rating", "f64", "1500.0", "Player initial Glicko-2 rating"),
    p(
        "rating_deviation",
        "f64",
        "350.0",
        "Player rating deviation (RD)",
    ),
    p(
        "volatility",
        "f64",
        "0.06",
        "Player rating volatility sigma",
    ),
    p(
        "tau",
        "f64",
        "0.5",
        "System volatility constraint constant tau",
    ),
    p(
        "matches",
        "{opponent_rating, opponent_rd?, score}[]",
        "[{\"opponent_rating\":1700,\"opponent_rd\":300,\"score\":1.0}]",
        "Rating-period match outcomes (score in {0.0, 0.5, 1.0})",
    ),
];

const ANALYTICS_ROUGHNESS_PARAMS: &[SolverParamSchema] = &[
    p("f1_hz", "f64", "440.0", "First partial frequency (Hz)"),
    p("f2_hz", "f64", "466.16", "Second partial frequency (Hz)"),
];

const ECONOMICS_REPLICATOR_PARAMS: &[SolverParamSchema] = &[p(
    "x",
    "f64",
    "0.4",
    "Strategy-1 population share in [0, 1]",
)];

const FINANCE_BSM_PARAMS: &[SolverParamSchema] = &[
    p("spot", "f64", "100.0", "Underlying spot price S"),
    p("strike", "f64", "100.0", "Option strike price K"),
    p("rate", "f64", "0.05", "Risk-free interest rate r"),
    p("volatility", "f64", "0.2", "Annualized volatility sigma"),
    p("time_to_expiry", "f64", "1.0", "Time to expiry T (years)"),
];

const MEDICINE_PK_PARAMS: &[SolverParamSchema] = &[
    p("dose", "f64", "500.0", "Oral drug dose (mg)"),
    p("ka", "f64", "1.2", "Absorption rate constant (1/h)"),
    p("ke", "f64", "0.2", "Elimination rate constant (1/h)"),
    p("volume", "f64", "50.0", "Volume of distribution (L)"),
    p("t", "f64", "2.0", "Evaluation time after dosing (h)"),
];

const ACTUARIAL_LIFE_PARAMS: &[SolverParamSchema] = &[
    p("age", "usize", "40", "Insured age in years (0..=95)"),
    p(
        "interest_rate",
        "f64",
        "0.04",
        "Annual effective interest rate",
    ),
];

const OR_EOQ_PARAMS: &[SolverParamSchema] = &[
    p("annual_demand", "f64", "1000.0", "Annual demand rate D"),
    p("ordering_cost", "f64", "50.0", "Fixed cost per order S"),
    p(
        "holding_cost",
        "f64",
        "2.0",
        "Annual holding cost per unit H",
    ),
];

const CLIMATE_CERA_PARAMS: &[SolverParamSchema] = &[p(
    "num_levels",
    "usize",
    "6",
    "Number of atmospheric vertical levels (2..=32)",
)];

fn lookup_params(id: &str) -> Option<&'static [SolverParamSchema]> {
    match id {
        "linalg_lu" => Some(LINALG_LU_PARAMS),
        "opt_linear_fit" => Some(OPT_LINEAR_FIT_PARAMS),
        "diffeq_rk4" => Some(DIFFEQ_RK4_PARAMS),
        "pde_heat_1d" => Some(PDE_HEAT_1D_PARAMS),
        "spectral_fft" => Some(SPECTRAL_FFT_PARAMS),
        "symbolic_poly" => Some(SYMBOLIC_POLY_PARAMS),
        "prob_beta_binomial" => Some(PROB_BETA_BINOMIAL_PARAMS),
        "physics_quantum_cg" => Some(PHYSICS_CG_PARAMS),
        "biology_hodgkin_huxley" => Some(BIOLOGY_HH_PARAMS),
        "epidemiology_sir" => Some(EPIDEMIOLOGY_SIR_PARAMS),
        "cs_isosurface_torus" => Some(CS_ISOSURFACE_PARAMS),
        "engineering_uart" => Some(ENGINEERING_UART_PARAMS),
        "ai_transformer" => Some(AI_TRANSFORMER_PARAMS),
        "analytics_glicko2" => Some(ANALYTICS_GLICKO2_PARAMS),
        "analytics_roughness" => Some(ANALYTICS_ROUGHNESS_PARAMS),
        "economics_replicator" => Some(ECONOMICS_REPLICATOR_PARAMS),
        "finance_black_scholes" => Some(FINANCE_BSM_PARAMS),
        "medicine_pk" => Some(MEDICINE_PK_PARAMS),
        "actuarial_life" => Some(ACTUARIAL_LIFE_PARAMS),
        "or_eoq" => Some(OR_EOQ_PARAMS),
        "climate_cera" => Some(CLIMATE_CERA_PARAMS),
        _ => None,
    }
}

fn build_example_json(params: &[SolverParamSchema]) -> String {
    let entries: Vec<String> = params
        .iter()
        .map(|param| format!("\"{}\":{}", param.name, param.default))
        .collect();
    format!("{{{}}}", entries.join(","))
}

/// Returns the metadata and input parameter schema for a registered solver.
pub(crate) fn describe_solver(id: &str) -> Result<SolverSchema, String> {
    let catalog = solver_catalog();
    let entry: &SolverDescriptor = catalog.iter().find(|s| s.id == id).ok_or_else(|| {
        format!(
            "Unknown solver `{id}`. Run `oxidize-cli list-solvers` to inspect available solvers."
        )
    })?;
    let parameters = lookup_params(entry.id)
        .ok_or_else(|| format!("No parameter schema registered for `{}`", entry.id))?;
    let example_json = build_example_json(parameters);
    Ok(SolverSchema {
        id: entry.id,
        tier: entry.tier,
        crate_name: entry.crate_name,
        required_feature: entry.required_feature,
        available: entry.available,
        outputs: entry.outputs,
        description: entry.description,
        parameters,
        example_json,
    })
}
