// [cite:pure_logic_order]
//! Finite partially ordered sets (`Poset`), Hasse cover relations, chains, and antichains.

use crate::error::{LogicOrderError, LogicResult};
use crate::mat_idx;

/// Validated finite partially ordered set $(P, \le)$ over $\{0, \dots, n - 1\}$.
///
/// Backed by a row-major $n \times n$ Boolean slice where `leq[a * n + b]` denotes $a \le b$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Poset<'a> {
    n: usize,
    leq: &'a [bool],
}

impl<'a> Poset<'a> {
    /// Validates reflexivity, antisymmetry, and transitivity on an $n \times n$ relation matrix.
    pub fn new(n: usize, leq: &'a [bool]) -> LogicResult<Self> {
        let expected = n.saturating_mul(n);
        if leq.len() != expected {
            return Err(LogicOrderError::DimensionMismatch {
                expected,
                actual: leq.len(),
            });
        }
        for i in 0..n {
            if !leq[mat_idx(i, i, n)] {
                return Err(LogicOrderError::NotReflexive { elem: i });
            }
        }
        for a in 0..n {
            for b in (a + 1)..n {
                if leq[mat_idx(a, b, n)] && leq[mat_idx(b, a, n)] {
                    return Err(LogicOrderError::NotAntisymmetric { a, b });
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                if !leq[mat_idx(a, b, n)] {
                    continue;
                }
                for c in 0..n {
                    if leq[mat_idx(b, c, n)] && !leq[mat_idx(a, c, n)] {
                        return Err(LogicOrderError::NotTransitive { a, b, c });
                    }
                }
            }
        }
        Ok(Self { n, leq })
    }

    /// Number of elements in the carrier set $\{0, \dots, n - 1\}$.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` when the carrier set is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Underlying $n \times n$ relation slice.
    #[must_use]
    pub const fn relation_slice(&self) -> &'a [bool] {
        self.leq
    }

    fn check_elem(&self, x: usize) -> LogicResult<()> {
        if x < self.n {
            Ok(())
        } else {
            Err(LogicOrderError::DimensionMismatch {
                expected: self.n,
                actual: x,
            })
        }
    }

    /// Queries $a \le b$.
    pub fn leq(&self, a: usize, b: usize) -> LogicResult<bool> {
        self.check_elem(a)?;
        self.check_elem(b)?;
        Ok(self.leq[a * self.n + b])
    }

    /// Queries strict order $a < b \iff (a \le b \land a \ne b)$.
    pub fn strict_lt(&self, a: usize, b: usize) -> LogicResult<bool> {
        Ok(a != b && self.leq(a, b)?)
    }

    /// Queries the Hasse covering relation $a \prec b \iff a < b \land \neg \exists c,\, a < c < b$.
    pub fn covers(&self, a: usize, b: usize) -> LogicResult<bool> {
        if !self.strict_lt(a, b)? {
            return Ok(false);
        }
        for c in 0..self.n {
            if c != a && c != b && self.leq[a * self.n + c] && self.leq[c * self.n + b] {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Writes all Hasse cover pairs `(lower, upper)` with `lower < upper` into `out_edges`.
    ///
    /// Returns the number of cover edges written.
    pub fn hasse_covers(&self, out_edges: &mut [(usize, usize)]) -> LogicResult<usize> {
        let mut count = 0usize;
        for a in 0..self.n {
            for b in 0..self.n {
                if self.covers(a, b)? {
                    if count >= out_edges.len() {
                        return Err(LogicOrderError::ScratchCapacityExceeded {
                            required: count + 1,
                            available: out_edges.len(),
                        });
                    }
                    out_edges[count] = (a, b);
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Returns `true` iff every pair in `subset` is comparable ($x \le y$ or $y \le x$).
    pub fn is_chain(&self, subset: &[usize]) -> LogicResult<bool> {
        for &x in subset {
            self.check_elem(x)?;
        }
        for i in 0..subset.len() {
            for j in (i + 1)..subset.len() {
                let (x, y) = (subset[i], subset[j]);
                if !self.leq[x * self.n + y] && !self.leq[y * self.n + x] {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Returns `true` iff `subset` has no duplicates and all distinct pairs are incomparable.
    pub fn is_antichain(&self, subset: &[usize]) -> LogicResult<bool> {
        for &x in subset {
            self.check_elem(x)?;
        }
        for i in 0..subset.len() {
            for j in (i + 1)..subset.len() {
                let (x, y) = (subset[i], subset[j]);
                if x == y || self.leq[x * self.n + y] || self.leq[y * self.n + x] {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Computes the poset height (maximum cardinality of a chain) using `dp_scratch` (`len >= n`).
    pub fn height(&self, dp_scratch: &mut [usize]) -> LogicResult<usize> {
        if dp_scratch.len() < self.n {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: self.n,
                available: dp_scratch.len(),
            });
        }
        if self.n == 0 {
            return Ok(0);
        }
        dp_scratch[..self.n].fill(1);
        for _ in 0..self.n {
            let mut changed = false;
            for a in 0..self.n {
                for b in 0..self.n {
                    if a != b && self.leq[a * self.n + b] && dp_scratch[a] + 1 > dp_scratch[b] {
                        dp_scratch[b] = dp_scratch[a] + 1;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(dp_scratch[..self.n].iter().copied().max().unwrap_or(0))
    }

    /// Writes all minimal elements of the poset into `out`, returning the count written.
    pub fn minimal_elements(&self, out: &mut [usize]) -> LogicResult<usize> {
        let mut count = 0usize;
        for x in 0..self.n {
            let is_min = (0..self.n).all(|y| y == x || !self.leq[y * self.n + x]);
            if is_min {
                if count >= out.len() {
                    return Err(LogicOrderError::ScratchCapacityExceeded {
                        required: count + 1,
                        available: out.len(),
                    });
                }
                out[count] = x;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Writes all maximal elements of the poset into `out`, returning the count written.
    pub fn maximal_elements(&self, out: &mut [usize]) -> LogicResult<usize> {
        let mut count = 0usize;
        for x in 0..self.n {
            let is_max = (0..self.n).all(|y| y == x || !self.leq[x * self.n + y]);
            if is_max {
                if count >= out.len() {
                    return Err(LogicOrderError::ScratchCapacityExceeded {
                        required: count + 1,
                        available: out.len(),
                    });
                }
                out[count] = x;
                count += 1;
            }
        }
        Ok(count)
    }
}
