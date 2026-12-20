//! Tier 3 domain solvers (part A: physics, biology, epidemiology, cs, engineering, ai).

use crate::io::SolverOutput;
use crate::solvers::SolverDescriptor;
use serde_json::Value;

pub(crate) fn domain_descriptors_a() -> Vec<SolverDescriptor> {
    let mk = |id, crate_name, feat, avail, outputs, description| SolverDescriptor {
        id,
        tier: "03_domains",
        crate_name,
        required_feature: Some(feat),
        available: avail,
        outputs,
        description,
    };
    vec![
        mk(
            "physics_quantum_cg",
            "domain_quantum",
            "quantum",
            cfg!(feature = "quantum"),
            "json,csv",
            "Quantum angular-momentum Clebsch-Gordan coefficient",
        ),
        mk(
            "biology_hodgkin_huxley",
            "domain_biology",
            "biology",
            cfg!(feature = "biology"),
            "json,csv",
            "Hodgkin-Huxley excitable neuron membrane potential integration",
        ),
        mk(
            "epidemiology_sir",
            "domain_epidemiology",
            "epidemiology",
            cfg!(feature = "epidemiology"),
            "json,csv",
            "Deterministic SIR compartmental epidemic model",
        ),
        mk(
            "cs_isosurface_torus",
            "domain_cs",
            "cs",
            cfg!(feature = "cs"),
            "json,csv,obj",
            "Marching Cubes 3D torus signed-distance isosurface extraction",
        ),
        mk(
            "engineering_uart",
            "domain_engineering",
            "engineering",
            cfg!(feature = "engineering"),
            "json,csv",
            "Asynchronous UART frame overhead and payload throughput calculator",
        ),
        mk(
            "ai_transformer",
            "domain_ai",
            "ai",
            cfg!(feature = "ai"),
            "json,csv",
            "Deterministic Transformer encoder forward pass summary",
        ),
    ]
}

pub(crate) fn try_run_domain_a(id: &str, payload: &Value) -> Option<Result<SolverOutput, String>> {
    match id {
        "physics_quantum_cg" => Some(run_physics_cg(payload)),
        "biology_hodgkin_huxley" => Some(run_biology_hh(payload)),
        "epidemiology_sir" => Some(run_epidemiology_sir(payload)),
        "cs_isosurface_torus" => Some(run_cs_isosurface(payload)),
        "engineering_uart" => Some(run_engineering_uart(payload)),
        "ai_transformer" => Some(run_ai_transformer(payload)),
        _ => None,
    }
}

#[cfg(not(feature = "quantum"))]
fn run_physics_cg(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `physics_quantum_cg` requires `--features quantum`".to_string())
}

#[cfg(feature = "quantum")]
fn run_physics_cg(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::check_finite;
    use oxidizemath::physics::quantum::clebsch_gordan;
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_j1")]
        j1: f64,
        #[serde(default = "d_m1")]
        m1: f64,
        #[serde(default = "d_j2")]
        j2: f64,
        #[serde(default = "d_m2")]
        m2: f64,
        #[serde(default = "d_j")]
        j: f64,
        #[serde(default = "d_m")]
        m: f64,
    }
    fn d_j1() -> f64 {
        1.5
    }
    fn d_m1() -> f64 {
        -0.5
    }
    fn d_j2() -> f64 {
        1.0
    }
    fn d_m2() -> f64 {
        1.0
    }
    fn d_j() -> f64 {
        2.5
    }
    fn d_m() -> f64 {
        0.5
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    for (k, v) in [
        ("j1", cfg.j1),
        ("m1", cfg.m1),
        ("j2", cfg.j2),
        ("m2", cfg.m2),
        ("j", cfg.j),
        ("m", cfg.m),
    ] {
        check_finite(k, v)?;
    }
    let coeff = clebsch_gordan(cfg.j1, cfg.m1, cfg.j2, cfg.m2, cfg.j, cfg.m);
    let mut metrics = Map::new();
    metrics.insert("coefficient".to_string(), json!(coeff));
    Ok(SolverOutput {
        solver: "physics_quantum_cg",
        metrics,
        series: vec![[cfg.j, coeff]],
        obj_mesh: None,
    })
}

#[cfg(not(feature = "biology"))]
fn run_biology_hh(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `biology_hodgkin_huxley` requires `--features biology`".to_string())
}

#[cfg(feature = "biology")]
fn run_biology_hh(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::{check_finite, check_iterations};
    use oxidizemath::biology::neuroscience::HodgkinHuxleyNeuron;
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_v0")]
        v0: f64,
        #[serde(default = "d_current")]
        current: f64,
        #[serde(default = "d_dt")]
        dt: f64,
        #[serde(default = "d_steps")]
        steps: usize,
    }
    fn d_v0() -> f64 {
        -65.0
    }
    fn d_current() -> f64 {
        10.0
    }
    fn d_dt() -> f64 {
        0.01
    }
    fn d_steps() -> usize {
        250
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let v0 = check_finite("v0", cfg.v0)?;
    let current = check_finite("current", cfg.current)?;
    let dt = check_finite("dt", cfg.dt)?;
    let steps = check_iterations("steps", cfg.steps, 1)?;
    let mut neuron = HodgkinHuxleyNeuron::new(v0);
    let mut peak_v = v0;
    let mut series = Vec::with_capacity(steps + 1);
    series.push([0.0, neuron.v()]);
    for i in 0..steps {
        neuron.update(dt, current);
        peak_v = peak_v.max(neuron.v());
        series.push([((i + 1) as f64) * dt, neuron.v()]);
    }
    let mut metrics = Map::new();
    metrics.insert("final_v".to_string(), json!(neuron.v()));
    metrics.insert("peak_v".to_string(), json!(peak_v));
    Ok(SolverOutput {
        solver: "biology_hodgkin_huxley",
        metrics,
        series,
        obj_mesh: None,
    })
}

#[cfg(not(feature = "epidemiology"))]
fn run_epidemiology_sir(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `epidemiology_sir` requires `--features epidemiology`".to_string())
}

#[cfg(feature = "epidemiology")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SirInput {
    #[serde(default = "sir_pop")]
    population: f64,
    #[serde(default = "sir_i0")]
    i0: f64,
    #[serde(default = "sir_beta")]
    beta: f64,
    #[serde(default = "sir_gamma")]
    gamma: f64,
    #[serde(default = "sir_dt")]
    dt: f64,
    #[serde(default = "sir_steps")]
    steps: usize,
}
#[cfg(feature = "epidemiology")]
fn sir_pop() -> f64 {
    1000.0
}
#[cfg(feature = "epidemiology")]
fn sir_i0() -> f64 {
    10.0
}
#[cfg(feature = "epidemiology")]
fn sir_beta() -> f64 {
    0.5
}
#[cfg(feature = "epidemiology")]
fn sir_gamma() -> f64 {
    0.1
}
#[cfg(feature = "epidemiology")]
fn sir_dt() -> f64 {
    0.1
}
#[cfg(feature = "epidemiology")]
fn sir_steps() -> usize {
    100
}

#[cfg(feature = "epidemiology")]
fn run_epidemiology_sir(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::{check_finite, check_iterations};
    use oxidizemath::epidemiology::SIRModel;
    use serde_json::{Map, json};

    let cfg: SirInput =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let mut model = SIRModel::new(
        check_finite("population", cfg.population)?,
        check_finite("i0", cfg.i0)?,
        check_finite("beta", cfg.beta)?,
        check_finite("gamma", cfg.gamma)?,
    )
    .map_err(|e| format!("Invalid SIR parameters: {e}"))?;
    let dt = check_finite("dt", cfg.dt)?;
    let steps = check_iterations("steps", cfg.steps, 1)?;
    let mut series = Vec::with_capacity(steps + 1);
    series.push([0.0, model.state().i]);
    for i in 0..steps {
        model.step(dt);
        series.push([((i + 1) as f64) * dt, model.state().i]);
    }
    let mut metrics = Map::new();
    metrics.insert("susceptible".to_string(), json!(model.state().s));
    metrics.insert("infected".to_string(), json!(model.state().i));
    metrics.insert("recovered".to_string(), json!(model.state().r));
    Ok(SolverOutput {
        solver: "epidemiology_sir",
        metrics,
        series,
        obj_mesh: None,
    })
}

#[cfg(not(feature = "cs"))]
fn run_cs_isosurface(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `cs_isosurface_torus` requires `--features cs`".to_string())
}

#[cfg(feature = "cs")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct IsosurfaceInput {
    #[serde(default = "iso_dim")]
    dim: usize,
    #[serde(default = "iso_major")]
    major_radius: f32,
    #[serde(default = "iso_minor")]
    minor_radius: f32,
}
#[cfg(feature = "cs")]
fn iso_dim() -> usize {
    16
}
#[cfg(feature = "cs")]
fn iso_major() -> f32 {
    2.0
}
#[cfg(feature = "cs")]
fn iso_minor() -> f32 {
    0.8
}

#[cfg(feature = "cs")]
fn run_cs_isosurface(payload: &Value) -> Result<SolverOutput, String> {
    use crate::io::{check_finite, check_grid_size};
    use oxidizemath::cs::geometry::isosurface::{Point3D, VoxelGrid, extract_isosurface};
    use serde_json::{Map, json};

    let cfg: IsosurfaceInput =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let dim = check_grid_size("dim", cfg.dim, 6)?.min(64);
    check_finite("major_radius", f64::from(cfg.major_radius))?;
    check_finite("minor_radius", f64::from(cfg.minor_radius))?;
    let min_b = -4.0_f32;
    let step = 8.0_f32 / (dim as f32);
    let mut data = Vec::with_capacity(dim * dim * dim);
    for z in 0..dim {
        let zc = min_b + (z as f32) * step;
        for y in 0..dim {
            let yc = min_b + (y as f32) * step;
            for x in 0..dim {
                let xc = min_b + (x as f32) * step;
                let r_xy = (xc * xc + yc * yc).sqrt();
                data.push(((r_xy - cfg.major_radius).powi(2) + zc * zc).sqrt() - cfg.minor_radius);
            }
        }
    }
    let grid = VoxelGrid::builder()
        .dimensions(dim, dim, dim)
        .data(data)
        .voxel_size(Point3D::new(step, step, step))
        .origin(Point3D::new(min_b, min_b, min_b))
        .build()
        .map_err(|e| format!("VoxelGrid build failed: {e}"))?;
    let mesh = extract_isosurface(&grid, 0.0).map_err(|e| format!("Isosurface failed: {e}"))?;
    let obj = oxidizemath::mesh::export_mesh_to_obj_string(&mesh)
        .map_err(|e| format!("OBJ export failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("dim".to_string(), json!(dim));
    metrics.insert("vertices".to_string(), json!(mesh.vertices.len()));
    metrics.insert("triangles".to_string(), json!(mesh.indices.len() / 3));
    Ok(SolverOutput {
        solver: "cs_isosurface_torus",
        metrics,
        series: Vec::new(),
        obj_mesh: Some(obj),
    })
}

#[cfg(not(feature = "engineering"))]
fn run_engineering_uart(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `engineering_uart` requires `--features engineering`".to_string())
}

#[cfg(feature = "engineering")]
fn run_engineering_uart(payload: &Value) -> Result<SolverOutput, String> {
    use oxidizemath::engineering::uart::{
        BaudRate, DataBits, TotalBits, calculate_uart_throughput,
    };
    use serde::Deserialize;
    use serde_json::{Map, json};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Input {
        #[serde(default = "d_baud")]
        baud_rate: u32,
    }
    fn d_baud() -> u32 {
        115_200
    }

    let cfg: Input =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    let baud = BaudRate::new(cfg.baud_rate);
    let total = TotalBits::new(10).map_err(|e| format!("Invalid frame bits: {e}"))?;
    let bits_per_sec = calculate_uart_throughput(baud, DataBits::new(8), total);
    let mut metrics = Map::new();
    metrics.insert("baud_rate".to_string(), json!(cfg.baud_rate));
    metrics.insert("bits_per_sec".to_string(), json!(bits_per_sec));
    metrics.insert("bytes_per_sec".to_string(), json!(bits_per_sec / 8.0));
    Ok(SolverOutput {
        solver: "engineering_uart",
        metrics,
        series: Vec::new(),
        obj_mesh: None,
    })
}

#[cfg(not(feature = "ai"))]
fn run_ai_transformer(_payload: &Value) -> Result<SolverOutput, String> {
    Err("Solver `ai_transformer` requires `--features ai`".to_string())
}

#[cfg(feature = "ai")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TransformerInput {
    #[serde(default = "ai_seq")]
    seq_len: usize,
    #[serde(default = "ai_d_model")]
    d_model: usize,
    #[serde(default = "ai_heads")]
    heads: usize,
}
#[cfg(feature = "ai")]
fn ai_seq() -> usize {
    4
}
#[cfg(feature = "ai")]
fn ai_d_model() -> usize {
    8
}
#[cfg(feature = "ai")]
fn ai_heads() -> usize {
    2
}

#[cfg(feature = "ai")]
fn run_ai_transformer(payload: &Value) -> Result<SolverOutput, String> {
    use oxidizemath::ai::transformer::Encoder;
    use oxidizemath::engine_linalg::DenseMatrix as DMatrix;
    use serde_json::{Map, json};

    let cfg: TransformerInput =
        serde_json::from_value(payload.clone()).map_err(|e| format!("Invalid input: {e}"))?;
    if !(1..=64).contains(&cfg.seq_len) {
        return Err(format!("`seq_len`={} out of bounds [1, 64]", cfg.seq_len));
    }
    if !(2..=128).contains(&cfg.d_model) {
        return Err(format!("`d_model`={} out of bounds [2, 128]", cfg.d_model));
    }
    if cfg.heads == 0 {
        return Err("`heads` must be >= 1 (got 0)".to_string());
    }
    if !cfg.d_model.is_multiple_of(cfg.heads) {
        return Err(format!(
            "`d_model` ({}) must be divisible by `heads` ({})",
            cfg.d_model, cfg.heads
        ));
    }
    let enc = Encoder::new(1, cfg.d_model, cfg.heads, cfg.d_model * 2);
    let input = DMatrix::from_element(cfg.seq_len, cfg.d_model, 0.5_f64);
    let out = enc.forward(input, None);
    let mut metrics = Map::new();
    metrics.insert("rows".to_string(), json!(out.nrows()));
    metrics.insert("cols".to_string(), json!(out.ncols()));
    let mean_abs = out.iter().map(|v| v.abs()).sum::<f64>() / (out.len().max(1) as f64);
    metrics.insert("mean_abs".to_string(), json!(mean_abs));
    Ok(SolverOutput {
        solver: "ai_transformer",
        metrics,
        series: Vec::new(),
        obj_mesh: None,
    })
}
