// [cite:math_commons]
//! Overflow-free Clebsch-Gordan angular momentum coupling via log-gamma boundary normalization
//! and bidirectional Schulten-Gordon three-term recurrence.

use math_scalars::CompensatedSum;

/// Clebsch-Gordan coefficient calculator for angular momentum coupling.
///
/// # Example
/// ```
/// use math_commons::wigner::ClebschGordan;
///
/// let cg = ClebschGordan {
///     tj1: 3,
///     tm1: -1,
///     tj2: 2,
///     tm2: 2,
///     tj12: 5,
///     tm12: 1,
/// };
/// let val = cg.value();
/// let expected = (3.0_f64 / 10.0).sqrt();
/// assert!((val - expected).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClebschGordan {
    /// Twice the first angular momentum quantum number ($2 j_1$).
    pub tj1: i32,
    /// Twice the first magnetic projection quantum number ($2 m_1$).
    pub tm1: i32,
    /// Twice the second angular momentum quantum number ($2 j_2$).
    pub tj2: i32,
    /// Twice the second magnetic projection quantum number ($2 m_2$).
    pub tm2: i32,
    /// Twice the coupled total angular momentum quantum number ($2 J$).
    pub tj12: i32,
    /// Twice the coupled magnetic projection quantum number ($2 M$).
    pub tm12: i32,
}

impl ClebschGordan {
    /// Evaluates the Clebsch-Gordan coefficient $\langle j_1 m_1 j_2 m_2 \mid J M \rangle$ via
    /// log-gamma boundary normalization and Schulten-Gordon three-term recurrence.
    #[cfg_attr(feature = "std", verified_engine::verified)]
    pub fn value(&self) -> f64 {
        eval_clebsch_gordan(
            i64::from(self.tj1),
            i64::from(self.tm1),
            i64::from(self.tj2),
            i64::from(self.tm2),
            i64::from(self.tj12),
            i64::from(self.tm12),
        )
    }
}

#[inline]
fn valid_quantum_numbers(tj1: i64, tm1: i64, tj2: i64, tm2: i64, tj: i64, tm: i64) -> bool {
    if tj1 < 0 || tj2 < 0 || tj < 0 {
        return false;
    }
    if tm1.abs() > tj1 || tm2.abs() > tj2 || tm.abs() > tj {
        return false;
    }
    if (tj1 - tm1) % 2 != 0 || (tj2 - tm2) % 2 != 0 || (tj - tm) % 2 != 0 {
        return false;
    }
    if tm1 + tm2 != tm {
        return false;
    }
    tj >= (tj1 - tj2).abs() && tj <= tj1 + tj2 && (tj1 + tj2 + tj) % 2 == 0
}

#[inline]
fn ln_fact(n: i64) -> f64 {
    if n <= 1 {
        0.0
    } else {
        libm::lgamma((n + 1) as f64)
    }
}

/// Evaluates $\langle j_1 m_1 j_2 m_2 \mid J M \rangle$ in closed form via `libm::lgamma` when
/// $J \in \{J_{\min}, J_{\max}\}$ (where the Racah sum collapses to a single non-cancelling term).
fn cg_single_term_lgamma(tj1: i64, tm1: i64, tj2: i64, tm2: i64, tj: i64, tm: i64) -> f64 {
    let t = 0_i64.max(tj2 - tj - tm1).max(tj1 - tj + tm2);
    let ln_tri = ln_fact((tj1 + tj2 - tj) / 2)
        + ln_fact((tj1 - tj2 + tj) / 2)
        + ln_fact((-tj1 + tj2 + tj) / 2)
        - ln_fact((tj1 + tj2 + tj) / 2 + 1);
    let ln_proj = ln_fact((tj1 + tm1) / 2)
        + ln_fact((tj1 - tm1) / 2)
        + ln_fact((tj2 + tm2) / 2)
        + ln_fact((tj2 - tm2) / 2)
        + ln_fact((tj - tm) / 2)
        + ln_fact((tj + tm) / 2);
    let ln_den = ln_fact(t / 2)
        + ln_fact((tj - tj2 + tm1 + t) / 2)
        + ln_fact((tj - tj1 - tm2 + t) / 2)
        + ln_fact((tj1 + tj2 - tj - t) / 2)
        + ln_fact((tj1 - tm1 - t) / 2)
        + ln_fact((tj2 + tm2 - t) / 2);
    let log_mag = 0.5 * (libm::log((tj + 1) as f64) + ln_tri + ln_proj) - ln_den;
    let sign = if (t / 2) % 2 != 0 { -1.0 } else { 1.0 };
    sign * libm::exp(log_mag)
}

#[inline]
fn sg_a_tilde(tj: i64, tj1: i64, tj2: i64, tm: i64) -> f64 {
    let d12 = (tj1 - tj2) as f64;
    let s12 = (tj1 + tj2 + 2) as f64;
    let jf = tj as f64;
    let mf = tm as f64;
    let prod = (jf * jf - d12 * d12) * (s12 * s12 - jf * jf) * (jf * jf - mf * mf);
    if prod <= 0.0 { 0.0 } else { libm::sqrt(prod) }
}

#[inline]
fn sg_b_tilde(tj: i64, tj1: i64, tj2: i64, tm1: i64, tm2: i64, tm: i64) -> f64 {
    let j1_term = (tj1 as f64) * ((tj1 + 2) as f64);
    let j2_term = (tj2 as f64) * ((tj2 + 2) as f64);
    let j_term = (tj as f64) * ((tj + 2) as f64);
    ((tj + 1) as f64) * ((j1_term - j2_term) * (tm as f64) - j_term * ((tm1 - tm2) as f64))
}

#[inline]
fn is_forbidden(tj: i64, tj1: i64, tj2: i64, tm1: i64, tm2: i64, tm: i64) -> bool {
    if tj <= 0 {
        return false;
    }
    let a0 = sg_a_tilde(tj, tj1, tj2, tm);
    let a1 = sg_a_tilde(tj + 2, tj1, tj2, tm);
    let b = 2.0 * sg_b_tilde(tj, tj1, tj2, tm1, tm2, tm);
    let disc_rhs = 4.0 * (tj as f64) * ((tj + 2) as f64) * a0 * a1;
    b * b > disc_rhs
}

#[derive(Clone, Copy)]
struct ScaledNorm {
    sum: CompensatedSum<f64>,
    exp2: i32,
}

impl ScaledNorm {
    const fn new() -> Self {
        Self {
            sum: CompensatedSum::new(),
            exp2: 0,
        }
    }

    fn push_weighted_sq(&mut self, weight: f64, val: f64, val_exp2: i32) {
        if val == 0.0 || weight <= 0.0 {
            return;
        }
        let v_exp = libm::ilogb(val) + val_exp2;
        let term_exp = 2 * v_exp;
        let mant = libm::scalbn(val, -libm::ilogb(val));
        let term_mant = weight * mant * mant;
        if self.sum.total() == 0.0 {
            self.sum = CompensatedSum::with_initial(term_mant);
            self.exp2 = term_exp;
            return;
        }
        let diff = term_exp - self.exp2;
        if diff > 256 {
            self.sum.scale(libm::scalbn(1.0, -diff));
            self.exp2 = term_exp;
            self.sum.push(term_mant);
        } else if diff >= -256 {
            self.sum.push(libm::scalbn(term_mant, diff));
        }
        let cur = self.sum.total();
        if cur > 0.0 && libm::ilogb(cur) > 256 {
            self.sum.scale(libm::scalbn(1.0, -256));
            self.exp2 += 256;
        }
    }

    fn merge_scaled(&mut self, other: Self, scale: f64, scale_exp2: i32) {
        let other_tot = other.sum.total();
        if other_tot <= 0.0 || scale == 0.0 {
            return;
        }
        let se = libm::ilogb(scale);
        let sm = libm::scalbn(scale, -se);
        let add_mant = other_tot * sm * sm;
        let add_exp = other.exp2 + 2 * (se + scale_exp2);
        if self.sum.total() == 0.0 {
            self.sum = CompensatedSum::with_initial(add_mant);
            self.exp2 = add_exp;
            return;
        }
        let diff = add_exp - self.exp2;
        if diff > 256 {
            self.sum.scale(libm::scalbn(1.0, -diff));
            self.exp2 = add_exp;
            self.sum.push(add_mant);
        } else if diff >= -256 {
            self.sum.push(libm::scalbn(add_mant, diff));
        }
    }
}

#[inline]
fn normalize_dyadic(v0: &mut f64, v1: &mut f64, exp2: &mut i32) {
    let m = v0.abs().max(v1.abs());
    if m > 0.0 {
        let e = libm::ilogb(m);
        if e.abs() > 256 {
            *v0 = libm::scalbn(*v0, -e);
            *v1 = libm::scalbn(*v1, -e);
            *exp2 += e;
        }
    }
}

fn eval_clebsch_gordan(tj1: i64, tm1: i64, tj2: i64, tm2: i64, tj: i64, tm: i64) -> f64 {
    if !valid_quantum_numbers(tj1, tm1, tj2, tm2, tj, tm) {
        return 0.0;
    }
    let tj_min = (tj1 - tj2).abs().max(tm.abs());
    let tj_max = tj1 + tj2;
    if tj == tj_max || tj == tj_min {
        return cg_single_term_lgamma(tj1, tm1, tj2, tm2, tj, tm);
    }

    let mut tj_lo = tj_min;
    while tj_lo < tj_max && is_forbidden(tj_lo, tj1, tj2, tm1, tm2, tm) {
        tj_lo += 2;
    }
    let mut tj_hi = tj_max;
    while tj_hi > tj_lo && is_forbidden(tj_hi, tj1, tj2, tm1, tm2, tm) {
        tj_hi -= 2;
    }
    let tj_mid_base = tj_lo + ((tj_hi - tj_lo) / 4) * 2;
    solve_schulten_gordon_interior(tj1, tm1, tj2, tm2, tj, tm, (tj_min, tj_mid_base, tj_max))
}

fn solve_schulten_gordon_interior(
    tj1: i64,
    tm1: i64,
    tj2: i64,
    tm2: i64,
    tj_target: i64,
    tm: i64,
    bounds: (i64, i64, i64),
) -> f64 {
    let (tj_min, tj_mid_base, tj_max) = bounds;
    let (psi_d_mid, psi_d_next, exp_d, norm_d_excl, target_d) =
        recur_downward(tj1, tm1, tj2, tm2, tm, (tj_mid_base, tj_max, tj_target));

    let use_next = tj_mid_base + 2 <= tj_max && psi_d_next.abs() > psi_d_mid.abs();
    let tj_meet = if use_next {
        tj_mid_base + 2
    } else {
        tj_mid_base
    };
    let psi_d_meet = if use_next { psi_d_next } else { psi_d_mid };
    let mut total_norm = norm_d_excl;
    if !use_next {
        total_norm.push_weighted_sq((tj_mid_base + 1) as f64, psi_d_mid, exp_d);
    }

    let (psi_u_meet, exp_u, norm_u, target_u) =
        recur_upward(tj1, tm1, tj2, tm2, tm, (tj_min, tj_meet, tj_target));

    let eu = libm::ilogb(psi_u_meet);
    let ed = libm::ilogb(psi_d_meet);
    let alpha_mant = libm::scalbn(psi_d_meet, -ed) / libm::scalbn(psi_u_meet, -eu);
    let alpha_exp = (ed + exp_d) - (eu + exp_u);
    total_norm.merge_scaled(norm_u, alpha_mant, alpha_exp);

    let (psi_t, exp_t) = if tj_target == tj_mid_base && use_next {
        (psi_d_mid, exp_d)
    } else if tj_target >= tj_meet {
        target_d
    } else {
        (target_u.0 * alpha_mant, target_u.1 + alpha_exp)
    };
    if psi_t == 0.0 {
        return 0.0;
    }

    let norm_m = total_norm.sum.total();
    let half_e = total_norm.exp2.div_euclid(2);
    let rem_e = total_norm.exp2.rem_euclid(2);
    let norm_root = libm::sqrt(if rem_e == 0 { norm_m } else { 2.0 * norm_m });
    let pt_e = libm::ilogb(psi_t);
    let nr_e = libm::ilogb(norm_root);
    let ratio = libm::scalbn(psi_t, -pt_e) / libm::scalbn(norm_root, -nr_e);
    libm::sqrt((tj_target + 1) as f64) * libm::scalbn(ratio, (pt_e + exp_t) - (nr_e + half_e))
}

type DownwardResult = (f64, f64, i32, ScaledNorm, (f64, i32));

fn recur_downward(
    tj1: i64,
    tm1: i64,
    tj2: i64,
    tm2: i64,
    tm: i64,
    range: (i64, i64, i64),
) -> DownwardResult {
    let (tj_stop, tj_max, tj_target) = range;
    let mut psi_curr = 1.0_f64;
    let mut psi_plus = 0.0_f64;
    let mut exp2 = 0_i32;
    let mut norm = ScaledNorm::new();
    let mut target = (0.0_f64, 0_i32);
    let mut cur_tj = tj_max;

    while cur_tj > tj_stop {
        norm.push_weighted_sq((cur_tj + 1) as f64, psi_curr, exp2);
        if cur_tj == tj_target {
            target = (psi_curr, exp2);
        }
        let a_cur = sg_a_tilde(cur_tj, tj1, tj2, tm);
        let a_plus = sg_a_tilde(cur_tj + 2, tj1, tj2, tm);
        let b_cur = 2.0 * sg_b_tilde(cur_tj, tj1, tj2, tm1, tm2, tm);
        let rhs = -(cur_tj as f64) * a_plus * psi_plus - b_cur * psi_curr;
        let psi_minus = rhs / (((cur_tj + 2) as f64) * a_cur);
        psi_plus = psi_curr;
        psi_curr = psi_minus;
        normalize_dyadic(&mut psi_curr, &mut psi_plus, &mut exp2);
        cur_tj -= 2;
    }
    if tj_stop == tj_target {
        target = (psi_curr, exp2);
    }
    (psi_curr, psi_plus, exp2, norm, target)
}

type UpwardResult = (f64, i32, ScaledNorm, (f64, i32));

fn recur_upward(
    tj1: i64,
    tm1: i64,
    tj2: i64,
    tm2: i64,
    tm: i64,
    range: (i64, i64, i64),
) -> UpwardResult {
    let (tj_min, tj_meet, tj_target) = range;
    let mut psi_curr = 1.0_f64;
    let mut psi_minus = 0.0_f64;
    let mut exp2 = 0_i32;
    let mut norm = ScaledNorm::new();
    let mut target = (0.0_f64, 0_i32);
    let mut cur_tj = tj_min;

    while cur_tj < tj_meet {
        norm.push_weighted_sq((cur_tj + 1) as f64, psi_curr, exp2);
        if cur_tj == tj_target {
            target = (psi_curr, exp2);
        }
        let psi_plus = if cur_tj == 0 {
            psi_curr * (tm1 as f64) / libm::sqrt((tj1 * (tj1 + 2)) as f64)
        } else {
            let a_cur = sg_a_tilde(cur_tj, tj1, tj2, tm);
            let a_plus = sg_a_tilde(cur_tj + 2, tj1, tj2, tm);
            let b_cur = 2.0 * sg_b_tilde(cur_tj, tj1, tj2, tm1, tm2, tm);
            let rhs = -((cur_tj + 2) as f64) * a_cur * psi_minus - b_cur * psi_curr;
            rhs / ((cur_tj as f64) * a_plus)
        };
        psi_minus = psi_curr;
        psi_curr = psi_plus;
        normalize_dyadic(&mut psi_curr, &mut psi_minus, &mut exp2);
        cur_tj += 2;
    }
    (psi_curr, exp2, norm, target)
}

#[cfg(test)]
mod tests;
