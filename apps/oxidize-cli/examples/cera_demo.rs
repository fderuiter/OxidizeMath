//! Example target for cera demo.
mod common;
use oxidizemath::climate::cera::Cera;
use oxidizemath::climate::config::CeraConfig;
use oxidizemath::climate::training::CeraTrainer;
use oxidizemath::engine_linalg::DenseMatrix as DMatrix;
use oxidizemath::math_rng::sample_closed_open;
use oxidizemath::rng::OxidizeRng;

fn main() {
    let io = common::ExampleIo::from_args();
    // 1. Configure the architecture
    let config = CeraConfig {
        in_channels: 2,      // e.g., Temp, Humidity
        latent_channels: 4,  // Compressed state
        aligned_channels: 2, // Invariant state
        num_levels: 10,      // Atmospheric levels
        output_size: 5,      // Prediction target
        epochs: 1,
        batch_size: 2,
        learning_rate: 0.01,
        lambda_pred: 1.0,
        lambda_emd: 0.1,
    };

    // 2. Initialize Model & Trainer
    let mut model = Cera::new(config).expect("Invalid config");
    let mut trainer = CeraTrainer::new(&mut model);

    // 3. Train on synthetic data (Batch Size * Num Levels, Channels)
    let mut rng = OxidizeRng::default();
    let inputs = DMatrix::<f32>::from_fn(20, 2, |_, _| sample_closed_open(&mut rng));
    let targets = DMatrix::<f32>::from_fn(2, 5, |_, _| sample_closed_open(&mut rng));
    let warm_inputs = DMatrix::<f32>::from_fn(20, 2, |_, _| sample_closed_open(&mut rng));

    trainer.train(&inputs, &targets, &warm_inputs);
    io.finish("cera_demo", serde_json::json!({ "status": "ok" }));
}
