//! Strict zero-heap-allocation proofs under `VerifiedEngine::run_verified` for `domain_cs` hot loops.

use domain_cs::cs::CsScratch;
use domain_cs::cs::dsp::{
    BiquadFilter, ButterworthIir, FirFilter, StftWorkspace, autocorrelation_into,
    levinson_durbin_into,
};
use domain_cs::cs::streaming::{BloomFilter, CountMinSketch, HyperLogLog, XorFilter};
use domain_cs::cs::systems::{ClosedJacksonNetwork, OpenJacksonNetwork, VectorClock};
use engine_spectral::WindowKind;
use math_scalars::Complex64;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn verified_zero_alloc_dsp_hot_loops() {
    let mut stft = StftWorkspace::new(64, 32, WindowKind::HannPeriodic).expect("stft");
    let signal = [0.25_f64; 128];
    let n_frames = stft.num_frames(signal.len()).expect("frames");
    let mut frames = vec![Complex64::new(0.0, 0.0); n_frames * stft.num_bins()];
    let mut recon = vec![0.0_f64; signal.len()];
    let mut norm = vec![0.0_f64; signal.len()];
    let mut bq =
        BiquadFilter::lowpass(48_000.0, 1000.0, core::f64::consts::FRAC_1_SQRT_2).expect("biquad");
    let mut bw = ButterworthIir::lowpass(4, 48_000.0, 1000.0).expect("butterworth");
    let fir =
        FirFilter::lowpass_windowed_sinc(15, 48_000.0, 4000.0, WindowKind::Hamming).expect("fir");
    let mut filt_out = [0.0_f64; 128];
    let mut acf = [0.0_f64; 5];
    let mut lpc_a = [0.0_f64; 4];
    let mut refl = [0.0_f64; 4];
    let mut prev = [0.0_f64; 4];

    let (res, metrics) = VerifiedEngine::run_verified(|| {
        stft.stft_into(&signal, &mut frames).expect("stft");
        stft.istft_into(&frames, n_frames, &mut recon, &mut norm)
            .expect("istft");
        bq.process_into(&signal, &mut filt_out).expect("biquad");
        bw.process_into(&signal, &mut filt_out)
            .expect("butterworth");
        fir.convolve_into(&signal, &mut filt_out).expect("fir");
        autocorrelation_into(&signal, &mut acf).expect("acf");
        acf[0] += 1.0;
        let _ = levinson_durbin_into(&acf, &mut lpc_a, &mut refl, &mut prev).expect("lpc");
        filt_out[127]
    });

    assert!(res.is_finite());
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}

#[test]
fn verified_zero_alloc_streaming_and_systems_hot_loops() {
    let mut hll = HyperLogLog::new(10).expect("hll");
    let mut cms = CountMinSketch::new(64, 4).expect("cms");
    let mut bloom = BloomFilter::with_fpr(128, 0.01).expect("bloom");
    let keys: Vec<u64> = (0..64_u64).collect();
    let xor = XorFilter::build_from_keys(&keys).expect("xor");

    let open = OpenJacksonNetwork::new(vec![2.0, 0.0], vec![5.0, 4.0], vec![0.0, 0.8, 0.25, 0.0])
        .expect("open");
    let mut scratch = CsScratch::with_capacity(OpenJacksonNetwork::required_scratch_bytes(2));
    let mut lam = [0.0; 2];
    let mut rho = [0.0; 2];
    let mut l_q = [0.0; 2];
    let mut w_q = [0.0; 2];

    let closed =
        ClosedJacksonNetwork::from_visit_ratios(vec![4.0, 5.0], vec![1.0, 0.5]).expect("closed");
    let mut x_c = [0.0; 2];
    let mut l_c = [0.0; 2];
    let mut w_c = [0.0; 2];
    let mut r_c = [0.0; 2];

    let mut vc1 = VectorClock::<4>::new();
    let mut vc2 = VectorClock::<4>::new();

    let (ok, metrics) = VerifiedEngine::run_verified(|| {
        for k in 0..64_u64 {
            hll.insert_u64(k);
            cms.update_u64(k, 1);
            bloom.insert_u64(k);
            assert!(bloom.contains_u64(k));
            assert!(xor.contains_u64(k));
        }
        let _ = open
            .solve_into(&mut scratch, &mut lam, &mut rho, &mut l_q, &mut w_q)
            .expect("open solve_into");
        let _ = closed
            .solve_mva_into(12, &mut x_c, &mut l_c, &mut w_c, &mut r_c)
            .expect("closed mva");
        let _ = vc1.tick(0).expect("tick");
        let _ = vc2.tick(1).expect("tick");
        vc2.merge(&vc1);
        vc1.happens_before(&vc2)
    });

    assert!(ok);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
