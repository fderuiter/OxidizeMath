use super::{AmbsDsp, AmbsError, modular_inverse};
use crate::math_types::{Integer, ops::Pow, ops::RemRounding};

#[verified_engine::verified]
fn push_zero_residue_roots(p: &Integer, k: u32, p_k: &Integer, out: &mut Vec<Integer>) {
    debug_assert!(*p >= 2, "prime base p must be at least 2");
    debug_assert!(k >= 1, "exponent k must be positive");
    let min_exp = k.div_ceil(2);
    let step = p.clone().pow(min_exp);
    let mut x = Integer::from(0);
    while x < *p_k {
        out.push(x.clone());
        x += &step;
    }
}

#[verified_engine::verified]
fn strip_p_adic_valuation(mut a_mod: Integer, p: &Integer) -> (u32, Integer) {
    debug_assert!(*p >= 2, "prime base p must be at least 2");
    debug_assert!(a_mod > 0, "residue must be positive before stripping");
    let mut v = 0_u32;
    while a_mod.is_divisible(p) {
        a_mod /= p.clone();
        v += 1;
    }
    (v, a_mod)
}

#[verified_engine::verified]
fn push_coprime_two_roots(a_prime: &Integer, k_prime: u32, out: &mut Vec<Integer>) {
    debug_assert!(k_prime >= 1, "reduced exponent k_prime must be positive");
    debug_assert!(
        !a_prime.is_even(),
        "coprime 2-adic residue a_prime must be odd"
    );
    if k_prime == 1 {
        out.push(Integer::from(1));
        return;
    }
    if k_prime == 2 {
        if a_prime.clone().rem_euc(&Integer::from(4)) == 1 {
            out.push(Integer::from(1));
            out.push(Integer::from(3));
        }
        return;
    }
    if a_prime.clone().rem_euc(&Integer::from(8)) != 1 {
        return;
    }

    let mut r = Integer::from(1);
    let mut half_step = Integer::from(4);
    let mut next_mod = Integer::from(16);
    for _ in 3..k_prime {
        let diff = (&r * &r) - a_prime;
        if !diff.is_divisible(&next_mod) {
            r += &half_step;
        }
        half_step *= Integer::from(2);
        next_mod *= Integer::from(2);
    }

    let half_mod = Integer::from(2).pow(k_prime - 1);
    let mod_k_prime = Integer::from(2).pow(k_prime);
    out.push(r.clone());
    out.push(&half_mod - &r);
    out.push(&half_mod + &r);
    out.push(&mod_k_prime - &r);
}

#[verified_engine::verified]
fn lift_coprime_odd_root(
    mut x_n: Integer,
    a_prime: &Integer,
    p: &Integer,
    k_prime: u32,
) -> Result<Integer, AmbsError> {
    debug_assert!(*p > 2, "odd prime p must exceed 2");
    debug_assert!(k_prime >= 1, "reduced exponent k_prime must be positive");
    if k_prime == 1 {
        return Ok(x_n);
    }
    let two_r1 = &x_n * Integer::from(2);
    let Some(f_prime_inv) = modular_inverse(&two_r1, p) else {
        return Err(AmbsError::ModuloError);
    };
    let mut p_n = p.clone();
    for _ in 1..k_prime {
        let f_x_n = (&x_n * &x_n) - a_prime;
        let term = (f_x_n / &p_n) * &f_prime_inv;
        let term_mod = term.rem_euc(p);
        x_n -= term_mod * &p_n;
        p_n *= p;
        x_n = x_n.rem_euc(&p_n);
    }
    Ok(x_n)
}

#[verified_engine::verified]
fn expand_stripped_roots(
    base_roots: &[Integer],
    p: &Integer,
    k: u32,
    half_v: u32,
    p_k: &Integer,
    out: &mut Vec<Integer>,
) {
    debug_assert!(*p >= 2, "prime base p must be at least 2");
    debug_assert!(half_v <= k, "half valuation must not exceed exponent k");
    let scale = p.clone().pow(half_v);
    let stride = p.clone().pow(k - half_v);
    for y in base_roots {
        let mut x = y * &scale;
        while x < *p_k {
            out.push(x.clone());
            x += &stride;
        }
    }
    out.sort();
    out.dedup();
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub(super) fn lift_prime_power_roots(
    a: &Integer,
    p: &Integer,
    k: u32,
) -> Result<Vec<Integer>, AmbsError> {
    if *p < 2 {
        return Err(AmbsError::ModuloError);
    }
    if k == 0 {
        return Ok(vec![Integer::from(0)]);
    }

    let p_k = p.clone().pow(k);
    let a_mod = a.clone().rem_euc(&p_k);
    let mut final_roots = Vec::new();
    if a_mod == 0 {
        push_zero_residue_roots(p, k, &p_k, &mut final_roots);
        return Ok(final_roots);
    }

    let (v, a_prime) = strip_p_adic_valuation(a_mod, p);
    if !v.is_multiple_of(2) {
        return Ok(final_roots);
    }

    let half_v = v / 2;
    let k_prime = k - v;
    let mut base_roots = if *p == 2 {
        let mut two_roots = Vec::new();
        push_coprime_two_roots(&a_prime, k_prime, &mut two_roots);
        two_roots
    } else {
        let mut odd_roots = AmbsDsp::tonelli_shanks(&a_prime, p)?;
        for root in &mut odd_roots {
            *root = lift_coprime_odd_root(root.clone(), &a_prime, p, k_prime)?;
        }
        odd_roots
    };

    if base_roots.is_empty() {
        return Ok(final_roots);
    }
    base_roots.sort();
    expand_stripped_roots(&base_roots, p, k, half_v, &p_k, &mut final_roots);
    Ok(final_roots)
}
