//! Strict `VerifiedAllocator` zero-allocation proofs for all `domain_cs` hot-loop solvers.

use domain_cs::cs::CsScratch;
use domain_cs::cs::coding::{
    crc32_ieee, hamming_secded_decode, hamming_secded_encode, ldpc_decode_min_sum_in_place,
    polar_decode_sc_in_place, polar_encode_in_place, rans_decode_in_place, rans_encode_in_place,
    reed_solomon_decode_in_place, reed_solomon_encode_in_place, tans_decode_in_place,
    tans_encode_in_place,
};
use domain_cs::cs::cryptography::{
    BilinearPairingCurve, MlDsaSecurityLevel, MlKemVariant, PairingPoint, ecdsa_p256_public_key,
    ecdsa_p256_sign, ecdsa_p256_verify, ed25519_public_key, ed25519_sign, ed25519_verify,
    ml_dsa_keygen_in_place, ml_dsa_sign_in_place, ml_dsa_verify_in_place, ml_kem_decaps_in_place,
    ml_kem_encaps_derand_in_place, ml_kem_keygen_derand_in_place, tate_pairing_with_distortion,
};
use domain_cs::cs::dsp::{
    BiquadFilter, ButterworthIir, FirFilter, StftWorkspace, autocorrelation_into,
    levinson_durbin_into,
};
use domain_cs::cs::formal_verification::{
    CnfView, CtlNode, DfaView, DiffConstraint, DiffUnsatWitness, Gate, KripkeView, LtlProperty,
    NfaSymbol, NfaTransition, NfaView, SatProofReport, SatStatus, SmtStatus, check_ctl_in_place,
    check_ltl_in_place, dfa_is_empty_in_place, nfa_accepts_in_place, solve_diff_logic_in_place,
    solve_sat_in_place, solve_smt_diff_cnf_in_place, tseitin_encode_in_place,
    verify_diff_unsat_witness, verify_rup_clause_in_place,
};
use domain_cs::cs::streaming::{BloomFilter, CountMinSketch, HyperLogLog, XorFilter};
use domain_cs::cs::systems::{ClosedJacksonNetwork, OpenJacksonNetwork, VectorClock};
use domain_cs::error::CsDomainError;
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

fn run_ecc_pairing_zero_alloc() -> Result<(), CsDomainError> {
    let sk_ec = [0x1234_5678_9ABC_DEF1, 0x0F0E_0D0C_0B0A_0908, 1, 0];
    let pk_ec = ecdsa_p256_public_key(&sk_ec)?;
    let sig_ec = ecdsa_p256_sign(&sk_ec, b"p256")?;
    ecdsa_p256_verify(&pk_ec, b"p256", &sig_ec)?;

    let seed_ed = [0x5A_u8; 32];
    let pk_ed = ed25519_public_key(&seed_ed)?;
    let sig_ed = ed25519_sign(&seed_ed, b"ed25519")?;
    ed25519_verify(&pk_ed, b"ed25519", &sig_ed)?;

    let curve = BilinearPairingCurve::new(59, 5)?;
    let pt = PairingPoint::from_fp(25, 30, 59);
    let _e = tate_pairing_with_distortion(&curve, pt, pt)?;
    Ok(())
}

fn run_crypto_zero_alloc(scratch: &mut CsScratch) -> Result<(), CsDomainError> {
    let sizes = MlKemVariant::MlKem512.sizes();
    let mut ek = [0_u8; 800];
    let mut dk = [0_u8; 1632];
    let mut ct = [0_u8; 768];
    let mut ss_enc = [0_u8; 32];
    let mut ss_dec = [0_u8; 32];
    let d = [0x11_u8; 32];
    let z = [0x22_u8; 32];
    let m = [0x33_u8; 32];
    ml_kem_keygen_derand_in_place(
        MlKemVariant::MlKem512,
        &d,
        &z,
        &mut ek[..sizes.ek_bytes],
        &mut dk[..sizes.dk_bytes],
        scratch,
    )?;
    ml_kem_encaps_derand_in_place(
        MlKemVariant::MlKem512,
        &ek,
        &m,
        &mut ct,
        &mut ss_enc,
        scratch,
    )?;
    ml_kem_decaps_in_place(MlKemVariant::MlKem512, &dk, &ct, &mut ss_dec, scratch)?;
    assert_eq!(ss_enc, ss_dec);

    let dsa_sz = MlDsaSecurityLevel::MlDsa44.sizes();
    let mut pk = [0_u8; 32 + 4 * 4 * 256];
    let mut sk = [0_u8; 96 + 4 * 12 * 256];
    let mut sig = [0_u8; 32 + 4 * 4 * 256];
    ml_dsa_keygen_in_place(
        MlDsaSecurityLevel::MlDsa44,
        &d,
        &mut pk[..dsa_sz.pk_bytes],
        &mut sk[..dsa_sz.sk_bytes],
        scratch,
    )?;
    ml_dsa_sign_in_place(
        MlDsaSecurityLevel::MlDsa44,
        &sk,
        b"zero-alloc",
        &mut sig[..dsa_sz.sig_bytes],
        scratch,
    )?;
    ml_dsa_verify_in_place(
        MlDsaSecurityLevel::MlDsa44,
        &pk,
        b"zero-alloc",
        &sig,
        scratch,
    )?;
    run_ecc_pairing_zero_alloc()
}

fn run_coding_zero_alloc(scratch: &mut CsScratch) -> Result<(), CsDomainError> {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    let cw = hamming_secded_encode(0x0D)?;
    assert_eq!(hamming_secded_decode(cw ^ 4)?.data, 0x0D);

    let mut rs_cw = [0_u8; 12];
    reed_solomon_encode_in_place(b"OXIDIZE!", 4, &mut rs_cw, scratch)?;
    rs_cw[1] ^= 0xAA;
    rs_cw[5] ^= 0x55;
    let rs_rep = reed_solomon_decode_in_place(&mut rs_cw, 4, scratch)?;
    assert_eq!(rs_rep.errors_corrected, 2);
    assert_eq!(&rs_cw[..8], b"OXIDIZE!");

    let row_ptr = [0_usize, 3, 6];
    let col_idx = [0_usize, 1, 2, 1, 2, 3];
    let llrs = [4.0, -0.5, 4.0, 4.0];
    let mut ldpc_out = [0_u8; 4];
    let rep =
        ldpc_decode_min_sum_in_place(&llrs, 2, &row_ptr, &col_idx, 10, &mut ldpc_out, scratch)?;
    assert!(rep.converged);

    let frozen = [1_u8, 1, 1, 0, 1, 0, 0, 0];
    let info = [1_u8, 0, 1, 1];
    let mut p_cw = [0_u8; 8];
    polar_encode_in_place(&info, &frozen, &mut p_cw)?;
    let mut p_llrs = [0.0_f64; 8];
    for i in 0..8 {
        p_llrs[i] = if p_cw[i] == 0 { 5.0 } else { -5.0 };
    }
    let mut p_dec = [0_u8; 4];
    polar_decode_sc_in_place(&p_llrs, &frozen, &mut p_dec, scratch)?;
    assert_eq!(p_dec, info);

    let freqs = [16_u16, 8, 4, 4];
    let syms = [0_u8, 1, 0, 2, 3, 0, 0, 1];
    let mut rans_buf = [0_u8; 64];
    let rmeta = rans_encode_in_place(&syms, &freqs, 5, &mut rans_buf)?;
    let mut r_out = [0_u8; 8];
    rans_decode_in_place(&rans_buf, rmeta, &freqs, 5, &mut r_out, scratch)?;
    assert_eq!(r_out, syms);

    let mut tans_buf = [0_u8; 64];
    let tmeta = tans_encode_in_place(&syms, &freqs, 5, &mut tans_buf, scratch)?;
    let mut t_out = [0_u8; 8];
    tans_decode_in_place(&tans_buf, tmeta, &freqs, 5, &mut t_out, scratch)?;
    assert_eq!(t_out, syms);
    Ok(())
}

fn run_formal_sat_smt_zero_alloc(scratch: &mut CsScratch) -> Result<(), CsDomainError> {
    let gates = [Gate::Input, Gate::Input, Gate::Xor(0, 1)];
    let mut lits = [0_i32; 32];
    let mut offs = [0_usize; 16];
    let sum = tseitin_encode_in_place(&gates, 2, &mut lits, &mut offs)?;
    let cnf = CnfView::try_new(
        sum.num_vars,
        &lits[..sum.num_lits],
        &offs[..=sum.num_clauses],
    )?;
    let mut model = [0_i8; 3];
    let mut proof = SatProofReport::default();
    let st = solve_sat_in_place(&cnf, 64, &mut model, Some(&mut proof), scratch)?;
    assert_eq!(st, SatStatus::Sat);
    assert!(verify_rup_clause_in_place(&cnf, &[3], scratch)?);

    let dcs = [
        DiffConstraint {
            x: 0,
            y: 1,
            bound: 2,
        },
        DiffConstraint {
            x: 1,
            y: 0,
            bound: -1,
        },
    ];
    let mut vals = [0_i64; 2];
    assert_eq!(
        solve_diff_logic_in_place(2, &dcs, &mut vals, None, scratch)?,
        SmtStatus::Sat
    );

    let unsat_dcs = [DiffConstraint {
        x: 0,
        y: 0,
        bound: i64::MIN,
    }];
    let mut wit_edges = [0_usize; 2];
    let mut wit = DiffUnsatWitness::new(&mut wit_edges);
    assert_eq!(
        solve_diff_logic_in_place(1, &unsat_dcs, &mut vals[..1], Some(&mut wit), scratch)?,
        SmtStatus::Unsat
    );
    assert!(verify_diff_unsat_witness(1, &unsat_dcs, wit.edges())?);

    let smt_cnf = CnfView::try_new(1, &[1], &[0, 1])?;
    let mut bmod = [0_i8; 1];
    let mut imod = [0_i64; 2];
    assert_eq!(
        solve_smt_diff_cnf_in_place(
            &smt_cnf,
            2,
            &[(1, dcs[0])],
            8,
            &mut bmod,
            &mut imod,
            scratch
        )?,
        SmtStatus::Sat
    );
    Ok(())
}

fn run_formal_zero_alloc(scratch: &mut CsScratch) -> Result<(), CsDomainError> {
    run_formal_sat_smt_zero_alloc(scratch)?;

    let dfa = DfaView {
        num_states: 2,
        alphabet_size: 2,
        start: 0,
        transitions: &[0, 1, 1, 0],
        accepting: &[0, 1],
    };
    assert!(!dfa_is_empty_in_place(&dfa, scratch)?);

    let nfa = NfaView {
        num_states: 3,
        start: 0,
        transitions: &[
            NfaTransition {
                from: 0,
                symbol: NfaSymbol::Epsilon,
                to: 1,
            },
            NfaTransition {
                from: 1,
                symbol: NfaSymbol::Literal(u16::MAX),
                to: 2,
            },
        ],
        accepting: &[0, 0, 1],
    };
    assert!(nfa_accepts_in_place(&nfa, &[u16::MAX], scratch)?);

    let kripke = KripkeView {
        num_states: 2,
        row_ptr: &[0, 1, 2],
        col_idx: &[1, 0],
        labels: &[1, 3],
        initial: &[1, 0],
    };
    let ctl = [CtlNode::Atom(0), CtlNode::Ag(0)];
    let mut sat_s = [0_u8; 2];
    assert!(check_ctl_in_place(&kripke, &ctl, 1, &mut sat_s, scratch)?);
    let mut wit = [0_usize; 4];
    let ltl = check_ltl_in_place(&kripke, LtlProperty::Globally(1), &mut wit, scratch)?;
    assert!(ltl.holds);
    Ok(())
}

#[test]
fn test_all_domain_cs_hot_loops_zero_heap_allocations() {
    let mut scratch = CsScratch::with_capacity(512 * 1024);
    let (res, metrics) = VerifiedEngine::run_verified(|| {
        run_crypto_zero_alloc(&mut scratch)?;
        run_coding_zero_alloc(&mut scratch)?;
        run_formal_zero_alloc(&mut scratch)?;
        Ok::<(), CsDomainError>(())
    });

    assert!(
        res.is_ok(),
        "All zero-alloc CS solvers must succeed: {res:?}"
    );
    assert_eq!(
        metrics.heap_allocations, 0,
        "Expected 0 heap allocations across all domain_cs hot loops, got {}",
        metrics.heap_allocations
    );
    assert_eq!(
        metrics.allocated_bytes, 0,
        "Expected 0 heap bytes across all domain_cs hot loops, got {}",
        metrics.allocated_bytes
    );
}
