// [cite:engine_diffeq]
//! Multi-channel commutative `Sriw1Solver` strong-order-1.5 convergence verification.

use super::linear_regression_slope;
use engine_diffeq::{
    CorrelatedWienerIncrement, ScalarWorkspace, SdeSystem, Sriw1Solver, StochasticCalculus,
};
use math_rng::OxidizeRng;

/// Coupled 2-state, 2-Wiener-channel commutative nonlinear SDE via orthogonal pushforward
/// $X_t = Q [\sinh(U_t), \sinh(V_t)]^\top$ with $Q = \frac{1}{5}[[4, -3], [3, 4]]$.
struct CoupledMultiChannelSinhSde {
    calculus: StochasticCalculus,
}

impl CoupledMultiChannelSinhSde {
    fn pull_back<T: math_commons::math_kernel::types::Scalar>(x: &[T]) -> (T, T) {
        let (c4, c3) = (T::from_f64(0.8), T::from_f64(0.6));
        (c4 * x[0] + c3 * x[1], -c3 * x[0] + c4 * x[1])
    }

    fn exact_state(&self, x0: [f64; 2], t: f64, w: [f64; 2]) -> [f64; 2] {
        let (y1, y2) = Self::pull_back(&x0);
        let u = y1.asinh() + 0.25 * t + 0.42 * w[0] + 0.24 * w[1];
        let v = y2.asinh() - 0.15 * t - 0.18 * w[0] + 0.38 * w[1];
        let (su, sv) = (u.sinh(), v.sinh());
        [0.8 * su - 0.6 * sv, 0.6 * su + 0.8 * sv]
    }
}

impl<T: math_commons::math_kernel::types::Scalar> SdeSystem<T> for CoupledMultiChannelSinhSde {
    fn state_dim(&self) -> usize {
        2
    }
    fn wiener_dim(&self) -> usize {
        2
    }
    fn drift(&self, _t: T, x: &[T], out: &mut [T]) {
        let (y1, y2) = Self::pull_back(x);
        let (c1, c2) = ((T::ONE + y1 * y1).sqrt(), (T::ONE + y2 * y2).sqrt());
        let mut f1 = T::from_f64(0.25) * c1;
        let mut f2 = T::from_f64(-0.15) * c2;
        if self.calculus == StochasticCalculus::Ito {
            f1 += T::from_f64(0.5 * (0.42_f64 * 0.42 + 0.24 * 0.24)) * y1;
            f2 += T::from_f64(0.5 * (0.18_f64 * 0.18 + 0.38 * 0.38)) * y2;
        }
        out[0] = T::from_f64(0.8) * f1 - T::from_f64(0.6) * f2;
        out[1] = T::from_f64(0.6) * f1 + T::from_f64(0.8) * f2;
    }
    fn diffusion(&self, _t: T, x: &[T], out: &mut [T]) {
        let (y1, y2) = Self::pull_back(x);
        let (c1, c2) = ((T::ONE + y1 * y1).sqrt(), (T::ONE + y2 * y2).sqrt());
        let s = [
            [T::from_f64(0.42), T::from_f64(0.24)],
            [T::from_f64(-0.18), T::from_f64(0.38)],
        ];
        for j in 0..2 {
            let (g1, g2) = (c1 * s[0][j], c2 * s[1][j]);
            out[j] = T::from_f64(0.8) * g1 - T::from_f64(0.6) * g2;
            out[2 + j] = T::from_f64(0.6) * g1 + T::from_f64(0.8) * g2;
        }
    }
}

fn integrate_multichannel_coarsened(
    sys: &CoupledMultiChannelSinhSde,
    sriw1: &Sriw1Solver,
    fine_dw: &[[f64; 2]],
    fine_dz: &[[f64; 2]],
    dt_fine: f64,
    ratio: usize,
    x0: [f64; 2],
) -> [f64; 2] {
    let steps = fine_dw.len() / ratio;
    let dt = dt_fine * (ratio as f64);
    let mut x = x0;
    let mut scratch = [0.0_f64; 96];
    for s in 0..steps {
        let (mut dw_c, mut dz_c, mut w_loc) = ([0.0_f64; 2], [0.0_f64; 2], [0.0_f64; 2]);
        for sub in 0..ratio {
            let idx = s * ratio + sub;
            for j in 0..2 {
                dz_c[j] += w_loc[j] * dt_fine + fine_dz[idx][j];
                w_loc[j] += fine_dw[idx][j];
                dw_c[j] += fine_dw[idx][j];
            }
        }
        let mut ws = ScalarWorkspace::new(&mut scratch);
        sriw1.step_with_correlated_increments(
            sys,
            (s as f64) * dt,
            dt,
            &dw_c,
            &dz_c,
            &mut x,
            &mut ws,
        );
    }
    x
}

#[test]
fn test_multichannel_commutative_sriw1_strong_order_1_5() {
    let sys_ito = CoupledMultiChannelSinhSde {
        calculus: StochasticCalculus::Ito,
    };
    let sys_strat = CoupledMultiChannelSinhSde {
        calculus: StochasticCalculus::Stratonovich,
    };
    let sriw_ito = Sriw1Solver::new(StochasticCalculus::Ito);
    let sriw_strat = Sriw1Solver::new(StochasticCalculus::Stratonovich);
    let (x0, n_fine, n_paths, ratios) =
        ([0.35_f64, -0.25_f64], 256_usize, 180_usize, [16, 8, 4, 2]);
    let dt_fine = 1.0 / (n_fine as f64);
    let (mut fine_dw, mut fine_dz) = (vec![[0.0_f64; 2]; n_fine], vec![[0.0_f64; 2]; n_fine]);
    let mut rng = OxidizeRng::new(0x5210_2026_1500_0002);
    let mut sq_err = [0.0_f64; 4];

    for p in 0..n_paths {
        let mut w_tot = [0.0_f64; 2];
        for k in 0..n_fine {
            for j in 0..2 {
                let inc = CorrelatedWienerIncrement::sample(dt_fine, &mut rng);
                fine_dw[k][j] = inc.dw;
                fine_dz[k][j] = inc.dz;
                w_tot[j] += inc.dw;
            }
        }
        let exact = sys_ito.exact_state(x0, 1.0, w_tot);
        for (r_idx, &ratio) in ratios.iter().enumerate() {
            let ap = integrate_multichannel_coarsened(
                &sys_ito, &sriw_ito, &fine_dw, &fine_dz, dt_fine, ratio, x0,
            );
            sq_err[r_idx] += (ap[0] - exact[0]).powi(2) + (ap[1] - exact[1]).powi(2);
        }
        if p == 0 {
            let sa = integrate_multichannel_coarsened(
                &sys_strat,
                &sriw_strat,
                &fine_dw,
                &fine_dz,
                dt_fine,
                2,
                x0,
            );
            assert!(((sa[0] - exact[0]).powi(2) + (sa[1] - exact[1]).powi(2)).sqrt() < 2.5e-3);
        }
    }

    let log_dts: Vec<f64> = ratios
        .iter()
        .map(|&r| (dt_fine * (r as f64)).ln())
        .collect();
    let log_rms: Vec<f64> = sq_err
        .iter()
        .map(|&s| (s / (n_paths as f64)).sqrt().ln())
        .collect();
    let order = linear_regression_slope(&log_dts, &log_rms);
    assert!(
        order >= 1.38,
        "Multi-channel SRIW1 strong order {order} < 1.38"
    );
}
