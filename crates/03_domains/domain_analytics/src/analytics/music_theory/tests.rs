use super::*;
use math_memory::OwnedByteArena;
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_commas_and_harmonic_cycle_drift() {
    let pc = pythagorean_comma();
    assert_eq!((pc.num, pc.den), (531_441, 524_288));
    assert!((pc.cents() - 23.46001).abs() < 1e-4);
    assert_eq!(pc.prime_limit(), 3);

    let sc = syntonic_comma();
    assert_eq!((sc.num, sc.den), (81, 80));
    assert!((sc.cents() - 21.50629).abs() < 1e-4);
    assert_eq!(sc.prime_limit(), 5);

    // Classic just-intonation comma pump: C -> F (4/3) -> D (5/6) -> G (4/3) -> C (2/3) = 80/81
    let cycle = [
        PrimeLimitRatio::new(4, 3).unwrap(),
        PrimeLimitRatio::new(5, 6).unwrap(),
        PrimeLimitRatio::new(4, 3).unwrap(),
        PrimeLimitRatio::new(2, 3).unwrap(),
    ];
    let drift = harmonic_cycle_comma_drift_cents(&cycle).unwrap();
    assert!(
        (drift - (-21.50629)).abs() < 1e-4,
        "expected -21.50629 cents drift, got {drift}"
    );

    // Verify 12 fifths minus 7 octaves equals the Pythagorean comma.
    let twelve_fifths = PrimeLimitRatio::new(3, 2).unwrap().checked_pow(12).unwrap();
    let seven_octaves = PrimeLimitRatio::new(2, 1).unwrap().checked_pow(7).unwrap();
    assert_eq!(twelve_fifths.checked_div(seven_octaves).unwrap(), pc);
}

#[test]
fn test_tonnetz_involutions_and_cycles() {
    let c_maj = Triad::new(0, TriadMode::Major);
    assert_eq!(c_maj.parallel(), Triad::new(0, TriadMode::Minor));
    assert_eq!(c_maj.leading_tone(), Triad::new(4, TriadMode::Minor));
    assert_eq!(c_maj.relative(), Triad::new(9, TriadMode::Minor));

    // Involutions: P^2 = L^2 = R^2 = id across all 24 triads.
    for root in 0..12 {
        for mode in [TriadMode::Major, TriadMode::Minor] {
            let t = Triad::new(root, mode);
            assert_eq!(t.parallel().parallel(), t);
            assert_eq!(t.leading_tone().leading_tone(), t);
            assert_eq!(t.relative().relative(), t);
        }
    }

    // Hexatonic cycle (P L)^3 = id and octatonic cycle (P R)^4 = id.
    let hex = [
        TonnetzOp::P,
        TonnetzOp::L,
        TonnetzOp::P,
        TonnetzOp::L,
        TonnetzOp::P,
        TonnetzOp::L,
    ];
    assert_eq!(apply_sequence(c_maj, &hex), c_maj);

    let oct = [
        TonnetzOp::P,
        TonnetzOp::R,
        TonnetzOp::P,
        TonnetzOp::R,
        TonnetzOp::P,
        TonnetzOp::R,
        TonnetzOp::P,
        TonnetzOp::R,
    ];
    assert_eq!(apply_sequence(c_maj, &oct), c_maj);
}

#[test]
fn test_bjorklund_euclidean_rhythms_and_zero_alloc() {
    let mut arena = OwnedByteArena::with_capacity(4096);
    let mut e58 = [false; 8];
    let mut e516 = [false; 16];

    let ((), metrics) = VerifiedEngine::run_verified(|| {
        bjorklund_rhythm_into(5, 8, &mut arena, &mut e58).unwrap();
        bjorklund_rhythm_into(5, 16, &mut arena, &mut e516).unwrap();
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert_eq!(e58, [true, false, true, true, false, true, true, false]);
    assert_eq!(
        e516,
        [
            true, false, false, true, false, false, true, false, false, true, false, false, true,
            false, false, false
        ]
    );
}

#[test]
fn test_plomp_levelt_roughness_ordering_and_zero_alloc() {
    let a4 = Partial::new(440.0, 1.0).unwrap();
    let minor_second = Partial::new(466.1638, 1.0).unwrap();
    let perfect_fifth = Partial::new(660.0, 1.0).unwrap();
    let octave = Partial::new(880.0, 1.0).unwrap();

    let ((r_unison, r_m2, r_p5, r_oct), metrics) = VerifiedEngine::run_verified(|| {
        (
            plomp_levelt_pair_roughness(a4, a4).unwrap(),
            plomp_levelt_pair_roughness(a4, minor_second).unwrap(),
            plomp_levelt_pair_roughness(a4, perfect_fifth).unwrap(),
            plomp_levelt_pair_roughness(a4, octave).unwrap(),
        )
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert!(r_unison.abs() < 1e-12);
    assert!(r_m2 > r_p5 && r_p5 > r_oct && r_oct > 0.0);

    // Major triad vs dissonant cluster spectrum.
    let c_maj = [
        Partial::new(261.63, 1.0).unwrap(),
        Partial::new(329.63, 1.0).unwrap(),
        Partial::new(392.00, 1.0).unwrap(),
    ];
    let cluster = [
        Partial::new(261.63, 1.0).unwrap(),
        Partial::new(277.18, 1.0).unwrap(),
        Partial::new(293.66, 1.0).unwrap(),
    ];
    let r_maj = plomp_levelt_spectrum_roughness(&c_maj).unwrap();
    let r_cluster = plomp_levelt_spectrum_roughness(&cluster).unwrap();
    assert!(
        r_cluster > r_maj * 2.0,
        "expected r_cluster ({r_cluster}) > 2 * r_maj ({r_maj})"
    );
}
