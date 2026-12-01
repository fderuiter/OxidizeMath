// [cite:pure_logic_order]
//! Monotone Galois connections, closure operators, and Knaster-Tarski fixed-point solvers.

use crate::error::{LogicOrderError, LogicResult};
use crate::lattice::CompleteLattice;
use crate::mat_idx;
use crate::poset::Poset;

/// Verifies that `map: P -> Q` (`map.len() == domain.len()`) is order-preserving:
/// $\forall x, y \in P,\; x \le_P y \implies f(x) \le_Q f(y)$.
pub fn verify_monotone_map(
    domain: &Poset<'_>,
    codomain: &Poset<'_>,
    map: &[usize],
) -> LogicResult<()> {
    let n = domain.len();
    let m = codomain.len();
    if map.len() != n {
        return Err(LogicOrderError::DimensionMismatch {
            expected: n,
            actual: map.len(),
        });
    }
    for &fx in map {
        if fx >= m {
            return Err(LogicOrderError::DimensionMismatch {
                expected: m,
                actual: fx,
            });
        }
    }
    let dom_rel = domain.relation_slice();
    let cod_rel = codomain.relation_slice();
    for x in 0..n {
        for y in 0..n {
            if dom_rel[mat_idx(x, y, n)] && !cod_rel[mat_idx(map[x], map[y], m)] {
                return Err(LogicOrderError::NotMonotone);
            }
        }
    }
    Ok(())
}

/// Validated monotone Galois connection $(\alpha, \gamma)$ between finite posets $P$ and $Q$:
/// $\forall x \in P,\, \forall y \in Q:\; \alpha(x) \le_Q y \iff x \le_P \gamma(y)$.
#[derive(Clone, Copy, Debug)]
pub struct GaloisConnection<'a> {
    lower_poset: Poset<'a>,
    upper_poset: Poset<'a>,
    alpha: &'a [usize],
    gamma: &'a [usize],
}

impl<'a> GaloisConnection<'a> {
    /// Verifies monotonicity of $\alpha: P \to Q$ and $\gamma: Q \to P$ and the adjunction equivalence.
    pub fn new(
        lower_poset: Poset<'a>,
        upper_poset: Poset<'a>,
        alpha: &'a [usize],
        gamma: &'a [usize],
    ) -> LogicResult<Self> {
        verify_monotone_map(&lower_poset, &upper_poset, alpha)?;
        verify_monotone_map(&upper_poset, &lower_poset, gamma)?;
        let n = lower_poset.len();
        let m = upper_poset.len();
        let p_rel = lower_poset.relation_slice();
        let q_rel = upper_poset.relation_slice();
        for x in 0..n {
            for y in 0..m {
                let lhs = q_rel[mat_idx(alpha[x], y, m)];
                let rhs = p_rel[mat_idx(x, gamma[y], n)];
                if lhs != rhs {
                    return Err(LogicOrderError::GaloisLawViolated { x, y });
                }
            }
        }
        Ok(Self {
            lower_poset,
            upper_poset,
            alpha,
            gamma,
        })
    }

    /// Lower adjoint $\alpha: P \to Q$ (abstraction map).
    #[must_use]
    pub const fn lower_adjoint(&self) -> &'a [usize] {
        self.alpha
    }

    /// Upper adjoint $\gamma: Q \to P$ (concretization map).
    #[must_use]
    pub const fn upper_adjoint(&self) -> &'a [usize] {
        self.gamma
    }

    /// Lower poset $P$.
    #[must_use]
    pub const fn lower_poset(&self) -> Poset<'a> {
        self.lower_poset
    }

    /// Upper poset $Q$.
    #[must_use]
    pub const fn upper_poset(&self) -> Poset<'a> {
        self.upper_poset
    }

    /// Computes the induced closure operator $c = \gamma \circ \alpha: P \to P$ into `out`.
    pub fn induced_closure(&self, out: &mut [usize]) -> LogicResult<()> {
        let n = self.lower_poset.len();
        if out.len() < n {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: n,
                available: out.len(),
            });
        }
        for (x, slot) in out.iter_mut().take(n).enumerate() {
            *slot = self.gamma[self.alpha[x]];
        }
        Ok(())
    }

    /// Computes the induced kernel (interior) operator $k = \alpha \circ \gamma: Q \to Q$ into `out`.
    pub fn induced_kernel(&self, out: &mut [usize]) -> LogicResult<()> {
        let m = self.upper_poset.len();
        if out.len() < m {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: m,
                available: out.len(),
            });
        }
        for (y, slot) in out.iter_mut().take(m).enumerate() {
            *slot = self.alpha[self.gamma[y]];
        }
        Ok(())
    }
}

/// Verifies closure-operator axioms on `poset`:
/// 1. Extensivity: $x \le c(x)$,
/// 2. Monotonicity: $x \le y \implies c(x) \le c(y)$,
/// 3. Idempotence: $c(c(x)) = c(x)$.
pub fn verify_closure_operator(poset: &Poset<'_>, cl: &[usize]) -> LogicResult<()> {
    verify_monotone_map(poset, poset, cl)?;
    let n = poset.len();
    let rel = poset.relation_slice();
    for x in 0..n {
        let cx = cl[x];
        if !rel[mat_idx(x, cx, n)] || cl[cx] != cx {
            return Err(LogicOrderError::NotAClosureOperator { elem: x });
        }
    }
    Ok(())
}

/// Computes the least fixed point $\mathrm{lfp}(f) = \bigwedge \{x \in L : f(x) \le x\}$ of a
/// monotone operator $f: L \to L$ on a finite-height [`CompleteLattice`] via ascending iteration:
///
/// $$
/// x_0 = \bot, \qquad x_{k+1} = f(x_k), \qquad \mathrm{lfp}(f) = x_{k^*} \text{ where } x_{k^* + 1} = x_{k^*}
/// $$
///
/// Reference: Tarski (1955), DOI: `10.2140/pjm.1955.5.285`.
///
/// # Stability
///
/// Enforces explicit monotonicity at every step (`x_k <= f(x_k)`) and terminates deterministically
/// within `max_steps`, returning [`LogicOrderError::NotMonotone`] or [`LogicOrderError::StepLimitExceeded`]
/// if violated.
///
/// # Domain of Validity
///
/// Valid for any monotone endomorphism `f` on a complete lattice satisfying the ascending chain
/// condition with height at most `max_steps`.
pub fn solve_tarski_lfp<L, F>(lattice: &L, mut f: F, max_steps: usize) -> LogicResult<L::Elem>
where
    L: CompleteLattice,
    F: FnMut(&L::Elem) -> L::Elem,
{
    let mut cur = lattice.bottom();
    for _ in 0..max_steps {
        let next = f(&cur);
        if !lattice.leq(&cur, &next) {
            return Err(LogicOrderError::NotMonotone);
        }
        if next == cur {
            return Ok(cur);
        }
        cur = next;
    }
    Err(LogicOrderError::StepLimitExceeded { max_steps })
}

/// Computes the greatest fixed point $\mathrm{gfp}(f) = \bigvee \{x \in L : x \le f(x)\}$ of a
/// monotone operator $f: L \to L$ on a finite-height [`CompleteLattice`] via descending iteration:
///
/// $$
/// y_0 = \top, \qquad y_{k+1} = f(y_k), \qquad \mathrm{gfp}(f) = y_{k^*} \text{ where } y_{k^* + 1} = y_{k^*}
/// $$
///
/// Reference: Tarski (1955), DOI: `10.2140/pjm.1955.5.285`.
///
/// # Stability
///
/// Verifies descending monotonicity (`f(y_k) <= y_k`) on every iterate and caps iterations at
/// `max_steps` with zero heap allocations.
///
/// # Domain of Validity
///
/// Valid for any monotone endomorphism `f` on a complete lattice satisfying the descending chain
/// condition with co-height at most `max_steps`.
pub fn solve_tarski_gfp<L, F>(lattice: &L, mut f: F, max_steps: usize) -> LogicResult<L::Elem>
where
    L: CompleteLattice,
    F: FnMut(&L::Elem) -> L::Elem,
{
    let mut cur = lattice.top();
    for _ in 0..max_steps {
        let next = f(&cur);
        if !lattice.leq(&next, &cur) {
            return Err(LogicOrderError::NotMonotone);
        }
        if next == cur {
            return Ok(cur);
        }
        cur = next;
    }
    Err(LogicOrderError::StepLimitExceeded { max_steps })
}
