//! End-to-end mathematical accuracy and convergence tests for `domain_cs`:
//! `cs::vision`, `cs::dsp`, `cs::streaming`, and `cs::systems`.

use core::f64::consts::PI;
use domain_cs::cs::CsScratch;
use domain_cs::cs::dsp::{
    BiquadFilter, ButterworthIir, FirFilter, MelFilterbank, StftWorkspace, autocorrelation_into,
    levinson_durbin_into, lpc_is_stable, lpc_predict_into,
};
use domain_cs::cs::streaming::{
    BloomFilter, CountMinSketch, HyperLogLog, KllSketch, TDigest, XorFilter,
};
use domain_cs::cs::systems::{
    CausalOrder, ClosedJacksonNetwork, OpenJacksonNetwork, QuorumSystem, VectorClock,
};
use domain_cs::cs::vision::{
    HomographyRansacConfig, IcpConfig, PinholeCamera, RigidTransform3D, calibrate_pinhole_dlt_into,
    decompose_essential_into, essential_from_fundamental, estimate_fundamental_8pt_into,
    estimate_homography_dlt_into, estimate_homography_ransac_into, icp_point_to_plane_into,
    kabsch_umeyama_into, triangulate_point_dlt_into,
};
use engine_spectral::WindowKind;
use math_memory::OwnedByteArena;
use math_scalars::Complex64;
use oxidize_core::mesh::FlatBvh;

fn rot_z(theta: f64) -> [f64; 9] {
    let (s, c) = theta.sin_cos();
    [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
}

fn apply_rt(r: &[f64; 9], t: &[f64; 3], s: f64, p: &[f64; 3]) -> [f64; 3] {
    [
        s * (r[0] * p[0] + r[1] * p[1] + r[2] * p[2]) + t[0],
        s * (r[3] * p[0] + r[4] * p[1] + r[5] * p[2]) + t[1],
        s * (r[6] * p[0] + r[7] * p[1] + r[8] * p[2]) + t[2],
    ]
}

#[test]
fn test_vision_kabsch_umeyama_and_icp_recovery() {
    let src = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
        [1.5, -0.5, 2.0],
        [-1.0, 1.2, 0.7],
    ];
    let r_true = rot_z(0.6);
    let t_true = [1.2, -0.8, 0.5];
    let s_true = 1.75;
    let dst: Vec<[f64; 3]> = src
        .iter()
        .map(|p| apply_rt(&r_true, &t_true, s_true, p))
        .collect();
    let mut arena = OwnedByteArena::with_capacity(64 * 1024);
    let tf = kabsch_umeyama_into(&src, &dst, true, &mut arena).expect("kabsch-umeyama");
    assert!((tf.scale - s_true).abs() < 1e-10);
    for (got, want) in tf.translation.iter().zip(&t_true) {
        assert!((got - want).abs() < 1e-10);
    }
    for (got, want) in tf.rotation.iter().zip(&r_true) {
        assert!((got - want).abs() < 1e-10);
    }
}

#[test]
fn test_vision_icp_point_to_plane_recovery() {
    let mut arena = OwnedByteArena::with_capacity(64 * 1024);
    // Point-to-plane ICP over a smooth paraboloid surface backed by FlatBvh
    let mut target_pts = Vec::new();
    let mut target_nrms = Vec::new();
    for ix in -6..=6 {
        for iy in -6..=6 {
            let x = ix as f64 * 0.25;
            let y = iy as f64 * 0.25;
            let z = 0.2 * (x * x + y * y);
            target_pts.push([x, y, z]);
            let nx = -0.4 * x;
            let ny = -0.4 * y;
            let nz = 1.0;
            let inv = (nx * nx + ny * ny + nz * nz).sqrt().recip();
            target_nrms.push([nx * inv, ny * inv, nz * inv]);
        }
    }
    let bvh = FlatBvh::from_points(&target_pts);
    let r_small = rot_z(-0.08);
    let t_small = [-0.06, 0.05, -0.04];
    let source_pts: Vec<[f64; 3]> = target_pts
        .iter()
        .step_by(2)
        .map(|p| apply_rt(&r_small, &t_small, 1.0, p))
        .collect();
    let icp = icp_point_to_plane_into(
        &source_pts,
        &bvh,
        &target_nrms,
        RigidTransform3D::identity(),
        IcpConfig::default(),
        &mut arena,
    )
    .expect("ICP convergence");
    assert!(
        icp.transform.rmse < 1e-2,
        "ICP RMSE too high: {}",
        icp.transform.rmse
    );
}

#[test]
fn test_vision_pinhole_homography_epipolar_and_triangulation() {
    let cam = PinholeCamera::new(800.0, 780.0, 320.0, 240.0).expect("valid pinhole");
    let r_ext = rot_z(0.25);
    let t_ext = [0.2, -0.1, 4.5];
    let world = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.2],
        [1.0, 1.0, -0.3],
        [-1.0, 1.0, 0.4],
        [0.0, 0.5, 0.8],
        [0.6, -0.4, -0.5],
        [-0.7, 0.2, 0.6],
        [0.3, 0.9, -0.2],
    ];
    let mut pixels = Vec::with_capacity(world.len());
    for p in &world {
        let p_cam = apply_rt(&r_ext, &t_ext, 1.0, p);
        pixels.push(cam.project(&p_cam).expect("in front of camera"));
    }
    let mut arena = OwnedByteArena::with_capacity(128 * 1024);
    let cal = calibrate_pinhole_dlt_into(&world, &pixels, &mut arena).expect("DLT calibration");
    assert!(cal.reprojection_rmse < 1e-6);
    assert!((cal.camera.fx - 800.0).abs() < 1e-3);
    assert!((cal.camera.fy - 780.0).abs() < 1e-3);
}

#[test]
fn test_vision_homography_dlt_and_ransac() {
    let mut arena = OwnedByteArena::with_capacity(128 * 1024);
    // Homography DLT + RANSAC with outliers
    let h_true = [1.1, 0.15, 20.0, -0.1, 0.95, -12.0, 0.0005, -0.0003, 1.0];
    let mut src_2d = Vec::new();
    let mut dst_2d = Vec::new();
    for i in 0..20 {
        let x = (i % 5) as f64 * 40.0 - 80.0;
        let y = (i / 5) as f64 * 35.0 - 50.0;
        let w = h_true[6] * x + h_true[7] * y + h_true[8];
        let u = (h_true[0] * x + h_true[1] * y + h_true[2]) / w;
        let v = (h_true[3] * x + h_true[4] * y + h_true[5]) / w;
        src_2d.push([x, y]);
        dst_2d.push(if i < 4 {
            [u + 150.0, v - 120.0]
        } else {
            [u, v]
        });
    }
    let _ = estimate_homography_dlt_into(&src_2d[4..10], &dst_2d[4..10], &mut arena)
        .expect("clean DLT homography");
    let ransac = estimate_homography_ransac_into(
        &src_2d,
        &dst_2d,
        HomographyRansacConfig {
            iterations: 200,
            inlier_threshold: 1.0,
            seed: 42,
        },
        &mut arena,
    )
    .expect("RANSAC homography");
    assert!(ransac.inliers >= 16);
}

#[test]
fn test_vision_epipolar_and_triangulation() {
    let cam = PinholeCamera::new(800.0, 780.0, 320.0, 240.0).expect("valid pinhole");
    let mut arena = OwnedByteArena::with_capacity(128 * 1024);
    // Stereo 8-point fundamental, essential decomposition, and DLT triangulation
    let k = cam.intrinsic_matrix();
    let r2 = rot_z(0.15);
    let t2 = [-0.6, 0.05, 0.1];
    let mut pts1 = Vec::new();
    let mut pts2 = Vec::new();
    let stereo_world = [
        [-0.8, -0.6, 3.0],
        [0.9, -0.5, 3.4],
        [0.7, 0.8, 2.8],
        [-0.6, 0.9, 3.7],
        [0.1, 0.2, 4.1],
        [-0.4, -0.2, 2.6],
        [0.5, -0.3, 3.9],
        [-0.2, 0.6, 3.2],
        [0.3, -0.7, 2.9],
        [-0.9, 0.4, 3.5],
    ];
    for p in &stereo_world {
        pts1.push(cam.project(p).expect("cam1"));
        let p2 = apply_rt(&r2, &t2, 1.0, p);
        pts2.push(cam.project(&p2).expect("cam2"));
    }
    let f = estimate_fundamental_8pt_into(&pts1, &pts2, &mut arena).expect("8-pt F");
    for (p1, p2) in pts1.iter().zip(&pts2) {
        let x1 = [p1[0], p1[1], 1.0];
        let x2 = [p2[0], p2[1], 1.0];
        let mut ep = 0.0;
        for r in 0..3 {
            for c in 0..3 {
                ep += x2[r] * f[r * 3 + c] * x1[c];
            }
        }
        assert!(ep.abs() < 1e-6, "epipolar residual too large: {ep}");
    }
    let e = essential_from_fundamental(&f, &k, &k);
    let (r_a, r_b, t_unit) = decompose_essential_into(&e, &mut arena).expect("decompose E");
    let t_norm = (t_unit[0] * t_unit[0] + t_unit[1] * t_unit[1] + t_unit[2] * t_unit[2]).sqrt();
    assert!((t_norm - 1.0).abs() < 1e-9);
    assert!(r_a.iter().all(|v| v.is_finite()) && r_b.iter().all(|v| v.is_finite()));

    let p1_mat = [
        k[0], k[1], k[2], 0.0, k[3], k[4], k[5], 0.0, k[6], k[7], k[8], 0.0,
    ];
    let mut p2_mat = [0.0; 12];
    for r in 0..3 {
        for c in 0..3 {
            p2_mat[r * 4 + c] =
                k[r * 3] * r2[c] + k[r * 3 + 1] * r2[3 + c] + k[r * 3 + 2] * r2[6 + c];
        }
        p2_mat[r * 4 + 3] = k[r * 3] * t2[0] + k[r * 3 + 1] * t2[1] + k[r * 3 + 2] * t2[2];
    }
    let tri = triangulate_point_dlt_into(&p1_mat, &p2_mat, &pts1[0], &pts2[0], &mut arena)
        .expect("triangulate");
    for i in 0..3 {
        assert!((tri[i] - stereo_world[0][i]).abs() < 1e-6);
    }
}

#[test]
fn test_dsp_stft_cola_biquads_butterworth_fir_and_lpc() {
    let win = 64;
    let hop = 32;
    let mut stft = StftWorkspace::new(win, hop, WindowKind::HannPeriodic).expect("stft");
    let signal: Vec<f64> = (0..256)
        .map(|i| {
            (2.0 * PI * 3.0 * i as f64 / 64.0).sin()
                + 0.4 * (2.0 * PI * 9.0 * i as f64 / 64.0).cos()
        })
        .collect();
    let n_frames = stft.num_frames(signal.len()).expect("frames");
    let mut frames = vec![Complex64::new(0.0, 0.0); n_frames * stft.num_bins()];
    stft.stft_into(&signal, &mut frames).expect("stft_into");
    let mut recon = vec![0.0; signal.len()];
    let mut norm = vec![0.0; signal.len()];
    stft.istft_into(&frames, n_frames, &mut recon, &mut norm)
        .expect("istft_into");
    for i in win..(signal.len() - win) {
        assert!(
            (recon[i] - signal[i]).abs() < 1e-11,
            "COLA mismatch at {i}: {} vs {}",
            recon[i],
            signal[i]
        );
    }

    // MFCC on a power frame
    let mel = MelFilterbank::new(16_000.0, win, 16, 100.0, 7600.0).expect("mel");
    let mut power = vec![0.0; n_frames * stft.num_bins()];
    stft.power_spectrogram_into(&signal, &mut power)
        .expect("power");
    let mut mfcc = vec![0.0; 8];
    let mut mel_scratch = vec![0.0; 16];
    mel.mfcc_into(&power[..stft.num_bins()], &mut mel_scratch, &mut mfcc)
        .expect("mfcc");
    assert!(mfcc.iter().all(|v| v.is_finite()));
}

#[test]
fn test_dsp_biquads_butterworth_fir_and_lpc() {
    // Audio EQ Cookbook biquad + Butterworth + FIR
    let lp = BiquadFilter::lowpass(48_000.0, 1000.0, core::f64::consts::FRAC_1_SQRT_2)
        .expect("biquad lp");
    assert!((lp.frequency_response(0.0, 48_000.0).norm() - 1.0).abs() < 1e-12);
    assert!(lp.frequency_response(23_999.0, 48_000.0).norm() < 1e-4);

    let peak = BiquadFilter::peaking_eq(48_000.0, 2000.0, 1.0, 6.0).expect("peaking eq");
    let gain_db = 20.0 * peak.frequency_response(2000.0, 48_000.0).norm().log10();
    assert!((gain_db - 6.0).abs() < 1e-6);

    let bw = ButterworthIir::lowpass(4, 48_000.0, 1000.0).expect("4th order Butterworth");
    assert!((bw.frequency_response(0.0, 48_000.0).norm() - 1.0).abs() < 1e-9);
    assert!(bw.frequency_response(10_000.0, 48_000.0).norm() < 1e-3);

    let fir = FirFilter::lowpass_windowed_sinc(31, 48_000.0, 4000.0, WindowKind::BlackmanHarris)
        .expect("FIR");
    let ones = vec![1.0; 64];
    let mut out = vec![0.0; 64];
    fir.convolve_into(&ones, &mut out).expect("FIR convolve");
    assert!((out[40] - 1.0).abs() < 1e-6);

    // Levinson-Durbin LPC on AR(2) signal
    let mut ar = vec![0.0; 512];
    for i in 2..ar.len() {
        let drive = ((i as f64 * 1.372_91_f64).sin() * 10_000.0).fract() - 0.5;
        ar[i] = 0.75 * ar[i - 1] - 0.5 * ar[i - 2] + drive;
    }
    let mut acf = [0.0; 5];
    autocorrelation_into(&ar, &mut acf).expect("acf");
    let mut lpc_a = [0.0; 4];
    let mut refl = [0.0; 4];
    let mut prev = [0.0; 4];
    let lpc = levinson_durbin_into(&acf, &mut lpc_a, &mut refl, &mut prev).expect("LPC");
    assert!(lpc.prediction_error > 0.0);
    assert!(lpc_is_stable(&refl));
    let mut pred = vec![0.0; ar.len()];
    lpc_predict_into(&ar, &lpc_a, &mut pred).expect("predict");
}

#[test]
fn test_streaming_sketches_and_filters() {
    let mut hll_a = HyperLogLog::new(12).expect("HLL p=12");
    let mut hll_b = HyperLogLog::new(12).expect("HLL p=12");
    for i in 0..5_000_u64 {
        hll_a.insert_u64(i);
    }
    for i in 2_500..10_000_u64 {
        hll_b.insert_u64(i);
    }
    hll_a.merge(&hll_b).expect("HLL merge");
    let est = hll_a.estimate();
    let rel_err = (est - 10_000.0).abs() / 10_000.0;
    assert!(rel_err < 0.06, "HLL rel error too high: {rel_err}");

    let mut cms = CountMinSketch::new(256, 4).expect("CMS");
    for _ in 0..50 {
        cms.update_u64(42, 1);
    }
    for k in 0..100_u64 {
        cms.update_u64(k + 1000, 1);
    }
    assert!(cms.estimate_u64(42) >= 50);
    assert!(cms.estimate_u64(42) <= 55);

    let mut bloom = BloomFilter::with_fpr(1000, 0.01).expect("Bloom");
    for k in 0..1000_u64 {
        bloom.insert_u64(k);
    }
    for k in 0..1000_u64 {
        assert!(bloom.contains_u64(k));
    }
    let fp = (10_000..12_000_u64)
        .filter(|&k| bloom.contains_u64(k))
        .count();
    assert!(fp < 80, "Bloom FPR too high: {fp}/2000");

    let keys: Vec<u64> = (0..500_u64).map(|k| k * 7 + 3).collect();
    let xor = XorFilter::build_from_keys(&keys).expect("XorFilter build");
    for &k in &keys {
        assert!(xor.contains_u64(k));
    }

    let mut td = TDigest::new(100.0).expect("TDigest");
    let mut kll = KllSketch::new(128).expect("KllSketch");
    for i in 1..=1000 {
        let v = i as f64;
        td.add(v, 1.0).expect("td add");
        kll.update(v).expect("kll update");
    }
    let td_p50 = td.quantile(0.5).expect("p50");
    let td_p99 = td.quantile(0.99).expect("p99");
    assert!((td_p50 - 500.5).abs() < 15.0);
    assert!((td_p99 - 990.5).abs() < 15.0);

    let mut kll_buf = vec![(0.0, 0_u64); kll.total_buffered().max(1)];
    let kll_p50 = kll.quantile_into(0.5, &mut kll_buf).expect("kll p50");
    assert!((kll_p50 - 500.5).abs() < 40.0);
}

#[test]
fn test_systems_jackson_vector_clock_and_quorum() {
    // Open Jackson network with feedback: P = [[0.0, 0.8], [0.25, 0.0]]
    // (I - P^T) lambda = gamma => lambda0 - 0.25 lambda1 = 2, -0.8 lambda0 + lambda1 = 0
    // => lambda1 = 0.8 lambda0 => 0.8 lambda0 = 2 => lambda0 = 2.5, lambda1 = 2.0
    let open = OpenJacksonNetwork::new(vec![2.0, 0.0], vec![5.0, 4.0], vec![0.0, 0.8, 0.25, 0.0])
        .expect("valid open Jackson");
    let sol = open.solve().expect("stable open Jackson");
    assert!((sol.throughputs[0] - 2.5).abs() < 1e-12);
    assert!((sol.throughputs[1] - 2.0).abs() < 1e-12);
    assert!((sol.utilizations[0] - 0.5).abs() < 1e-12);
    assert!((sol.utilizations[1] - 0.5).abs() < 1e-12);
    assert!((sol.total_mean_customers - 2.0).abs() < 1e-12);
    assert!((sol.total_mean_response_time - 1.0).abs() < 1e-12);

    // Closed Jackson network via routing matrix -> MVA conservation sum L_i(K) == K
    let closed = ClosedJacksonNetwork::from_routing(
        vec![4.0, 5.0, 6.0],
        vec![0.0, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    .expect("closed Jackson from routing");
    let mva = closed.solve_mva(10).expect("MVA K=10");
    let total_l: f64 = mva.mean_queue_lengths.iter().sum();
    assert!((total_l - 10.0).abs() < 1e-11);
    assert!(mva.system_throughput > 0.0);

    // Open Jackson zero-alloc scratch path
    let mut scratch = CsScratch::with_capacity(OpenJacksonNetwork::required_scratch_bytes(2));
    let mut lam = [0.0; 2];
    let mut rho = [0.0; 2];
    let mut l_q = [0.0; 2];
    let mut w_q = [0.0; 2];
    let (l_tot, _) = open
        .solve_into(&mut scratch, &mut lam, &mut rho, &mut l_q, &mut w_q)
        .expect("solve_into");
    assert!((l_tot - 2.0).abs() < 1e-12);

    // VectorClock causal ordering
    let mut a = VectorClock::<3>::new();
    let mut b = VectorClock::<3>::new();
    assert_eq!(a.compare(&b), CausalOrder::Equal);
    a.tick(0).expect("tick 0");
    assert!(!a.happens_before(&b));
    assert_eq!(a.compare(&b), CausalOrder::After);
    b.tick(1).expect("tick 1");
    assert!(a.is_concurrent(&b));
    b.merge(&a);
    assert!(a.happens_before(&b));

    // QuorumSystem
    let maj5 = QuorumSystem::majority(5).expect("majority 5");
    assert!(maj5.has_intersection_property());
    assert!(maj5.is_minimal());
    let avail_exact = maj5.availability(0.8).expect("exact avail");
    let avail_binom = QuorumSystem::majority_availability(5, 0.8).expect("binom avail");
    assert!((avail_exact - avail_binom).abs() < 1e-12);

    let grid = QuorumSystem::grid(3, 3).expect("3x3 grid");
    assert!(grid.has_intersection_property());
    assert!(grid.is_minimal());
    assert!(QuorumSystem::read_write_intersects(5, 3, 3).expect("rw"));
    assert!(!QuorumSystem::read_write_intersects(5, 2, 3).expect("rw"));
}

#[test]
fn test_count_min_sketch_rectangular_wide_and_deep_tables() {
    // Wide sketch (width > depth) and narrow/deep sketch (depth > width):
    // either orientation would panic or corrupt counts if (row, col) were swapped.
    for &(width, depth) in &[(17_usize, 5_usize), (4_usize, 9_usize)] {
        let mut cms = CountMinSketch::new(width, depth).expect("rectangular CMS");
        cms.update_u64(101, 7);
        cms.update_u64(202, 13);
        cms.update_u64(101, 5);
        assert!(cms.estimate_u64(101) >= 12);
        assert!(cms.estimate_u64(202) >= 13);
        assert!(cms.estimate_u64(303) <= cms.estimate_u64(101) + cms.estimate_u64(202));
    }
}
