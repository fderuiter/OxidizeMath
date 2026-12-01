// [cite:pure_logic_order]
//! # Logic, Order Theory, and Automated Reasoning
//!
//! Re-exports all `#![no_std]` Tier 1 discrete logic and order-theoretic kernels from
//! [`pure_logic_order`] (arena-backed propositional/FOL ASTs, Tseitin CNF, DPLL and 1-UIP CDCL SAT,
//! Martelli-Montanari unification, SKI combinators, finite posets, lattices, Galois connections,
//! Knaster-Tarski fixed points, and fuzzy/rough sets), alongside ergonomic `Iterator` adapters.

pub use pure_logic_order::*;

/// Universal Quantifier ($\forall$) over an `Iterator`.
///
/// For `#![no_std]` slice domains without closure boxing, prefer [`forall_slice`].
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::logic::forall;
///
/// let domain = vec![2, 4, 6, 8];
/// assert!(forall(domain.into_iter(), |x| x % 2 == 0));
/// ```
#[verified_engine::verified]
pub fn forall<I, F>(domain: I, p: F) -> bool
where
    I: Iterator,
    F: Fn(I::Item) -> bool,
{
    for item in domain {
        if !p(item) {
            return false;
        }
    }
    true
}

/// Existential Quantifier ($\exists$) over an `Iterator`.
///
/// For `#![no_std]` slice domains, prefer [`exists_slice`].
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::logic::exists;
///
/// let domain = vec![1, 3, 5, 8];
/// assert!(exists(domain.into_iter(), |x| x % 2 == 0));
/// ```
#[verified_engine::verified]
pub fn exists<I, F>(domain: I, p: F) -> bool
where
    I: Iterator,
    F: Fn(I::Item) -> bool,
{
    for item in domain {
        if p(item) {
            return true;
        }
    }
    false
}

/// Negation of a Universal Quantifier: $\neg \[\forall x, P(x)\] \iff \exists x, \neg P(x)$.
///
/// Superseded on slice domains by `#![no_std]` [`negate_forall_slice`].
#[verified_engine::verified]
pub fn negate_forall<I, F>(domain: I, p: F) -> bool
where
    I: Iterator + Clone,
    F: Fn(I::Item) -> bool,
{
    exists(domain, |x| !p(x))
}

/// Negation of an Existential Quantifier: $\neg \[\exists x, P(x)\] \iff \forall x, \neg P(x)$.
///
/// Superseded on slice domains by `#![no_std]` [`negate_exists_slice`].
#[verified_engine::verified]
pub fn negate_exists<I, F>(domain: I, p: F) -> bool
where
    I: Iterator + Clone,
    F: Fn(I::Item) -> bool,
{
    forall(domain, |x| !p(x))
}

/// Computationally checks $P(n)$ across `1..=limit` by delegating to `#![no_std]`
/// [`verify_bounded_induction`].
#[verified_engine::verified]
pub fn verify_induction<F>(limit: usize, p: F) -> bool
where
    F: Fn(usize) -> bool,
{
    let steps = limit.saturating_sub(1) as u64;
    verify_bounded_induction(1, steps, |n| usize::try_from(n).is_ok_and(&p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_quantifiers() {
        let evens = vec![2, 4, 6, 8];
        assert!(forall(evens.clone().into_iter(), |x| x % 2 == 0));
        assert!(!exists(evens.into_iter(), |x| x % 2 != 0));

        let mixed = vec![1, 2, 3];
        assert!(!forall(mixed.clone().into_iter(), |x| x % 2 == 0));
        assert!(exists(mixed.into_iter(), |x| x % 2 == 0));
    }

    #[test]
    #[verified_engine::verified]
    fn test_negations() {
        let evens = vec![2, 4, 6];
        assert!(!negate_forall(evens.clone().into_iter(), |x| x % 2 == 0));
        assert!(!negate_forall_slice(&evens, |x| x % 2 == 0));

        let mixed = vec![1, 2, 3];
        assert!(negate_forall(mixed.clone().into_iter(), |x| x % 2 == 0));
        assert!(negate_exists_slice(&evens, |x| x % 2 != 0));
    }

    #[test]
    #[verified_engine::verified]
    fn test_induction_sum() {
        let prop = |n: usize| {
            let sum: usize = (1..=n).sum();
            sum == n * (n + 1) / 2
        };
        assert!(verify_induction(100, prop));
    }

    #[test]
    #[verified_engine::verified]
    fn test_tier1_dpll_and_knaster_tarski_reexports() {
        let mut offsets = [0usize; 32];
        let mut lits = [Lit::pos(0); 96];
        let mut row = [Lit::pos(0); 4];
        let mut builder = CnfBuilder::new(&mut offsets, &mut lits).unwrap();
        let vars = encode_pigeonhole(4, 3, &mut row, &mut builder).unwrap();
        let cnf = builder.finish(vars).unwrap();

        let mut assign = [0i8; 16];
        let mut trail = [Lit::pos(0); 16];
        let mut trail_lim = [0usize; 16];
        let mut dec_phase = [0u8; 16];
        let mut cl_copy = [Lit::pos(0); 96];
        let mut wh = [usize::MAX; 32];
        let mut wn = [usize::MAX; 64];
        let mut model = [false; 16];
        let mut dpll = DpllScratch {
            assign: &mut assign,
            trail: &mut trail,
            trail_lim: &mut trail_lim,
            decision_phase: &mut dec_phase,
            clause_lits: &mut cl_copy,
            watch_head: &mut wh,
            watch_next: &mut wn,
        };
        let res = solve_dpll(&cnf, DpllConfig::default(), &mut dpll, &mut model).unwrap();
        assert_eq!(res, SatOutcome::Unsat);

        let lat = PowersetLattice::new(3).unwrap();
        let lfp = solve_tarski_lfp(&lat, |&s| s | 0b001, 16).unwrap();
        assert_eq!(lfp, 0b001);
    }
}
