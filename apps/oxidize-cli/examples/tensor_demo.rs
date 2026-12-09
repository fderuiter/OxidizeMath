//! Example target for tensor demo.
mod common;
use oxidizemath::pure_math::tensor::{RiemannianMetric, christoffel_symbols};
use oxidizemath::{DenseMatrix as DMatrix, DenseVector as DVector};

fn main() {
    let io = common::ExampleIo::from_args();
    // Metric for a 2D sphere (Radius = 1.0)
    let metric = RiemannianMetric::new(|p: &DVector<f64>| {
        let theta = p[0];
        let g11 = 1.0;
        let g22 = theta.sin().powi(2);
        DMatrix::from_row_slice(2, 2, &[g11, 0.0, 0.0, g22])
    });

    // Compute symbols at theta = 45 degrees
    let point = DVector::from_vec(vec![std::f64::consts::FRAC_PI_4, 0.0]);
    let gammas = christoffel_symbols(&metric, &point).expect("Singular metric");

    println!("Gamma^theta_phi_phi: {:.4}", gammas[0][(1, 1)]); // -0.5000
    io.finish("tensor_demo", serde_json::json!({ "status": "ok" }));
}
