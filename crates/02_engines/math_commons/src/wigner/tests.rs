// [cite:math_commons]
//! Unit tests for Clebsch-Gordan / Wigner 3j evaluation across selection guards and high spin.

use super::ClebschGordan;

#[test]
#[verified_engine::verified]
fn test_cg_selection_guards_reject_unphysical_states() {
    for bad in [
        ClebschGordan {
            tj1: -2,
            tm1: 0,
            tj2: 2,
            tm2: 0,
            tj12: 2,
            tm12: 0,
        },
        ClebschGordan {
            tj1: 2,
            tm1: 4,
            tj2: 2,
            tm2: -2,
            tj12: 2,
            tm12: 2,
        },
        ClebschGordan {
            tj1: 2,
            tm1: 1,
            tj2: 2,
            tm2: 1,
            tj12: 2,
            tm12: 2,
        },
        ClebschGordan {
            tj1: 3,
            tm1: 0,
            tj2: 1,
            tm2: 0,
            tj12: 2,
            tm12: 0,
        },
        ClebschGordan {
            tj1: 4,
            tm1: 0,
            tj2: 4,
            tm2: 0,
            tj12: 10,
            tm12: 0,
        },
    ] {
        assert_eq!(bad.value(), 0.0);
    }
}

#[test]
#[verified_engine::verified]
fn test_cg_condon_shortley_signs_and_exchange_symmetry() {
    let cg_max = ClebschGordan {
        tj1: 3,
        tm1: -1,
        tj2: 2,
        tm2: 2,
        tj12: 5,
        tm12: 1,
    };
    let cg_mid = ClebschGordan {
        tj1: 3,
        tm1: -1,
        tj2: 2,
        tm2: 2,
        tj12: 3,
        tm12: 1,
    };
    let cg_min = ClebschGordan {
        tj1: 3,
        tm1: -1,
        tj2: 2,
        tm2: 2,
        tj12: 1,
        tm12: 1,
    };
    assert!((cg_max.value() - (3.0_f64 / 10.0).sqrt()).abs() < 1e-14);
    assert!((cg_mid.value() + (8.0_f64 / 15.0).sqrt()).abs() < 1e-14);
    assert!((cg_min.value() - (1.0_f64 / 6.0).sqrt()).abs() < 1e-14);

    let sym_pos = (ClebschGordan {
        tj1: 2,
        tm1: 2,
        tj2: 2,
        tm2: 0,
        tj12: 2,
        tm12: 2,
    })
    .value();
    let sym_neg = (ClebschGordan {
        tj1: 2,
        tm1: 0,
        tj2: 2,
        tm2: 2,
        tj12: 2,
        tm12: 2,
    })
    .value();
    assert!((sym_pos - 0.5_f64.sqrt()).abs() < 1e-14);
    assert!((sym_neg + 0.5_f64.sqrt()).abs() < 1e-14);
}

#[test]
#[verified_engine::verified]
fn test_cg_high_spin_j90_unitarity_and_parity() {
    let sing_90 = (ClebschGordan {
        tj1: 180,
        tm1: 40,
        tj2: 180,
        tm2: -40,
        tj12: 0,
        tm12: 0,
    })
    .value();
    assert!((sing_90 - 1.0 / (181.0_f64).sqrt()).abs() < 1e-14);

    let mut unitarity = 0.0_f64;
    for tj in (40..=360).step_by(2) {
        let v = (ClebschGordan {
            tj1: 180,
            tm1: 60,
            tj2: 180,
            tm2: -20,
            tj12: tj,
            tm12: 40,
        })
        .value();
        assert!(v.is_finite());
        unitarity += v * v;
    }
    assert!((unitarity - 1.0).abs() < 1e-12);

    for odd_tj in [182_i32, 358_i32] {
        let odd_val = (ClebschGordan {
            tj1: 180,
            tm1: 0,
            tj2: 180,
            tm2: 0,
            tj12: odd_tj,
            tm12: 0,
        })
        .value();
        assert!(odd_val.abs() < 1e-14);
    }
}
