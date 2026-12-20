//! Criterion wall-clock benchmarks across all thirteen Tier 3 scientific domain crates.

#![cfg(not(target_arch = "wasm32"))]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use oxidizemath::actuarial::mortality::{GompertzMakeham, LifeTable};
use oxidizemath::ai::transformer::Encoder;
use oxidizemath::analytics::music_theory::roughness::{Partial, plomp_levelt_pair_roughness};
use oxidizemath::biology::neuroscience::HodgkinHuxleyNeuron;
use oxidizemath::climate::cera::Cera;
use oxidizemath::climate::config::CeraConfig;
use oxidizemath::cs::algorithms::sorting::linear::radix_sort;
use oxidizemath::economics::game_theory::evolutionary::ReplicatorDynamics;
use oxidizemath::engineering::uart::{BaudRate, DataBits, TotalBits, calculate_uart_throughput};
use oxidizemath::epidemiology::SIRModel;
use oxidizemath::finance::black_scholes::{BlackScholesParams, black_scholes_merton};
use oxidizemath::medicine::pharmacokinetics::{PKParameters, concentration_bateman};
use oxidizemath::or::inventory::solve_eoq;
use oxidizemath::physics::quantum::clebsch_gordan;
use oxidizemath::{DenseMatrix, DenseVector};
use std::hint::black_box;

fn bench_domains_science(c: &mut Criterion) {
    let mut group = c.benchmark_group("tier3_domains_science");

    group.bench_function("domain_physics_clebsch_gordan", |b| {
        b.iter(|| black_box(clebsch_gordan(black_box(1.5), -0.5, 1.0, 1.0, 2.5, 0.5)))
    });

    group.bench_function("domain_biology_hodgkin_huxley_20", |b| {
        b.iter(|| {
            let mut n = HodgkinHuxleyNeuron::new(-65.0);
            for _ in 0..20 {
                n.update(0.01, black_box(10.0));
            }
            black_box(n.v())
        })
    });

    group.bench_function("domain_epidemiology_sir_20", |b| {
        b.iter(|| {
            let mut m = SIRModel::new(1000.0, 10.0, 0.5, 0.1).unwrap();
            for _ in 0..20 {
                m.step(black_box(0.1));
            }
            black_box(m.state().i)
        })
    });

    group.finish();
}

fn bench_domains_systems(c: &mut Criterion) {
    let mut group = c.benchmark_group("tier3_domains_systems");

    let sort_data: Vec<u64> = (0..256).rev().collect();
    group.bench_function("domain_cs_radix_sort_256", |b| {
        b.iter(|| black_box(radix_sort(black_box(&sort_data)).sorted_data[0]))
    });

    let total_bits = TotalBits::new(10).unwrap();
    group.bench_function("domain_engineering_uart", |b| {
        b.iter(|| {
            black_box(calculate_uart_throughput(
                BaudRate::new(black_box(115_200)),
                DataBits::new(8),
                total_bits,
            ))
        })
    });

    let enc = Encoder::new(1, 8, 2, 16);
    let ai_in = DenseMatrix::from_element(4, 8, 0.5_f64);
    group.bench_function("domain_ai_transformer_enc", |b| {
        b.iter_batched(
            || ai_in.clone(),
            |input| black_box(enc.forward(black_box(input), None).nrows()),
            BatchSize::SmallInput,
        )
    });

    let cera_cfg = CeraConfig {
        in_channels: 2,
        latent_channels: 4,
        aligned_channels: 2,
        num_levels: 6,
        output_size: 3,
        epochs: 1,
        batch_size: 2,
        learning_rate: 0.01,
        lambda_pred: 1.0,
        lambda_emd: 0.1,
    };
    group.bench_function("domain_climate_cera_init", |b| {
        b.iter_batched(
            || cera_cfg.clone(),
            |cfg| black_box(Cera::new(black_box(cfg)).unwrap().config.num_levels),
            BatchSize::SmallInput,
        )
    });

    group.finish();
}

fn bench_domains_quant(c: &mut Criterion) {
    let mut group = c.benchmark_group("tier3_domains_quant");

    let p1 = Partial::new(440.0, 1.0).unwrap();
    let p2 = Partial::new(466.16, 1.0).unwrap();
    group.bench_function("domain_analytics_roughness", |b| {
        b.iter(|| black_box(plomp_levelt_pair_roughness(black_box(p1), black_box(p2)).unwrap()))
    });

    let payoff = DenseMatrix::from_row_slice(2, 2, &[3.0, 0.0, 5.0, 1.0]);
    let rep = ReplicatorDynamics::new(payoff).unwrap();
    let state = DenseVector::from_vec(vec![0.4, 0.6]);
    let mut deriv = DenseVector::zeros(2);
    group.bench_function("domain_economics_replicator", |b| {
        b.iter(|| {
            rep.derivative_in_place(black_box(&state), &mut deriv);
            black_box(deriv[0])
        })
    });

    let bsm = BlackScholesParams::new(100.0, 100.0, 0.05, 0.2, 1.0).unwrap();
    group.bench_function("domain_finance_black_scholes", |b| {
        b.iter(|| black_box(black_scholes_merton(black_box(&bsm)).call.price))
    });

    let pk = PKParameters::new(1.0, 500.0, 1.2, 0.2, 50.0).unwrap();
    group.bench_function("domain_medicine_pk_bateman", |b| {
        b.iter(|| black_box(concentration_bateman(black_box(&pk), black_box(2.0))))
    });

    let law = GompertzMakeham::new(0.00022, 2.7e-6, 1.124).unwrap();
    let table = LifeTable::from_gompertz_makeham(&law, 0, 100, 100_000.0).unwrap();
    group.bench_function("domain_actuarial_whole_life_nsp", |b| {
        b.iter(|| black_box(table.whole_life_nsp(black_box(40), 0.04).unwrap()))
    });

    group.bench_function("domain_or_eoq", |b| {
        b.iter(|| {
            black_box(
                solve_eoq(black_box(1000.0), 50.0, 2.0)
                    .unwrap()
                    .order_quantity,
            )
        })
    });

    group.finish();
}

mod bench_group {
    use super::{
        bench_domains_quant, bench_domains_science, bench_domains_systems, criterion_group,
    };
    criterion_group!(
        benches,
        bench_domains_science,
        bench_domains_systems,
        bench_domains_quant
    );
}

criterion_main!(bench_group::benches);
