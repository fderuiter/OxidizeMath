// [cite:pure_logic_order]
//! Lattice, bounded lattice, distributive lattice, and complete lattice traits and verifiers.

use crate::error::{LogicOrderError, LogicResult};
use crate::poset::Poset;

/// Algebraic lattice $(L, \lor, \land)$ with binary join (least upper bound) and meet (greatest lower bound).
pub trait Lattice {
    /// Carrier element type.
    type Elem: Clone + PartialEq;

    /// Binary join $a \lor b = \sup\{a, b\}$.
    fn join(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;

    /// Binary meet $a \land b = \inf\{a, b\}$.
    fn meet(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;

    /// Induced partial order $a \le b \iff (a \lor b) = b$.
    fn leq(&self, a: &Self::Elem, b: &Self::Elem) -> bool {
        self.join(a, b) == *b
    }
}

/// Bounded lattice $(L, \lor, \land, \bot, \top)$ possessing least element $\bot$ and greatest element $\top$.
pub trait BoundedLattice: Lattice {
    /// Least element $\bot$ satisfying $\bot \lor a = a$ and $\bot \land a = \bot$.
    fn bottom(&self) -> Self::Elem;

    /// Greatest element $\top$ satisfying $\top \land a = a$ and $\top \lor a = \top$.
    fn top(&self) -> Self::Elem;
}

/// Distributive bounded lattice satisfying $a \land (b \lor c) = (a \land b) \lor (a \land c)$.
pub trait DistributiveLattice: BoundedLattice {}

/// Complete lattice admitting arbitrary suprema ($\bigvee S$) and infima ($\bigwedge S$) over finite slices.
pub trait CompleteLattice: BoundedLattice {
    /// Supremum $\bigvee_{x \in S} x$ (returns $\bot$ when `subset` is empty).
    fn sup_slice(&self, subset: &[Self::Elem]) -> Self::Elem {
        let mut acc = self.bottom();
        for item in subset {
            acc = self.join(&acc, item);
        }
        acc
    }

    /// Infimum $\bigwedge_{x \in S} x$ (returns $\top$ when `subset` is empty).
    fn inf_slice(&self, subset: &[Self::Elem]) -> Self::Elem {
        let mut acc = self.top();
        for item in subset {
            acc = self.meet(&acc, item);
        }
        acc
    }
}

/// Powerset Boolean algebra $(\mathcal{P}(\{0, \dots, k-1\}), \cup, \cap, \emptyset, U)$ encoded as `u64` bitmasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowersetLattice {
    universe_bits: u32,
    mask: u64,
}

impl PowersetLattice {
    /// Constructs the powerset lattice on `universe_bits` elements (`0 <= universe_bits <= 64`).
    pub const fn new(universe_bits: u32) -> LogicResult<Self> {
        if universe_bits > 64 {
            return Err(LogicOrderError::DimensionMismatch {
                expected: 64,
                actual: universe_bits as usize,
            });
        }
        let mask = if universe_bits == 64 {
            u64::MAX
        } else if universe_bits == 0 {
            0
        } else {
            (1u64 << universe_bits) - 1
        };
        Ok(Self {
            universe_bits,
            mask,
        })
    }

    /// Number of ground elements in the universe.
    #[must_use]
    pub const fn universe_bits(&self) -> u32 {
        self.universe_bits
    }

    /// Complement $\overline{x} = \top \setminus x$ inside the universe mask.
    #[must_use]
    pub const fn complement(&self, x: u64) -> u64 {
        (!x) & self.mask
    }
}

impl Lattice for PowersetLattice {
    type Elem = u64;

    fn join(&self, a: &u64, b: &u64) -> u64 {
        (*a | *b) & self.mask
    }

    fn meet(&self, a: &u64, b: &u64) -> u64 {
        (*a & *b) & self.mask
    }
}

impl BoundedLattice for PowersetLattice {
    fn bottom(&self) -> u64 {
        0
    }

    fn top(&self) -> u64 {
        self.mask
    }
}

impl DistributiveLattice for PowersetLattice {}
impl CompleteLattice for PowersetLattice {}

/// Validated finite complete lattice extracted from a non-empty [`Poset`].
#[derive(Clone, Copy, Debug)]
pub struct FiniteLattice<'a> {
    poset: Poset<'a>,
    join_table: &'a [usize],
    meet_table: &'a [usize],
    bottom: usize,
    top: usize,
}

fn find_lub(poset: &Poset<'_>, a: usize, b: usize) -> LogicResult<usize> {
    use crate::mat_idx;
    let n = poset.len();
    let rel = poset.relation_slice();
    let mut candidate: Option<usize> = None;
    for u in 0..n {
        if !rel[mat_idx(a, u, n)] || !rel[mat_idx(b, u, n)] {
            continue;
        }
        let is_least = (0..n)
            .all(|v| !(rel[mat_idx(a, v, n)] && rel[mat_idx(b, v, n)]) || rel[mat_idx(u, v, n)]);
        if is_least {
            if candidate.is_some() {
                return Err(LogicOrderError::NotALattice { a, b });
            }
            candidate = Some(u);
        }
    }
    candidate.ok_or(LogicOrderError::NotALattice { a, b })
}

fn find_glb(poset: &Poset<'_>, a: usize, b: usize) -> LogicResult<usize> {
    use crate::mat_idx;
    let n = poset.len();
    let rel = poset.relation_slice();
    let mut candidate: Option<usize> = None;
    for l in 0..n {
        if !rel[mat_idx(l, a, n)] || !rel[mat_idx(l, b, n)] {
            continue;
        }
        let is_greatest = (0..n)
            .all(|v| !(rel[mat_idx(v, a, n)] && rel[mat_idx(v, b, n)]) || rel[mat_idx(v, l, n)]);
        if is_greatest {
            if candidate.is_some() {
                return Err(LogicOrderError::NotALattice { a, b });
            }
            candidate = Some(l);
        }
    }
    candidate.ok_or(LogicOrderError::NotALattice { a, b })
}

impl<'a> FiniteLattice<'a> {
    /// Tabulates and verifies binary joins and meets for every pair in a non-empty [`Poset`].
    pub fn from_poset(
        poset: Poset<'a>,
        join_buf: &'a mut [usize],
        meet_buf: &'a mut [usize],
    ) -> LogicResult<Self> {
        let n = poset.len();
        if n == 0 {
            return Err(LogicOrderError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let nn = n * n;
        if join_buf.len() < nn || meet_buf.len() < nn {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: nn,
                available: join_buf.len().min(meet_buf.len()),
            });
        }
        for a in 0..n {
            for b in 0..n {
                join_buf[crate::mat_idx(a, b, n)] = find_lub(&poset, a, b)?;
                meet_buf[crate::mat_idx(a, b, n)] = find_glb(&poset, a, b)?;
            }
        }
        let mut bot = 0usize;
        let mut top = 0usize;
        for x in 1..n {
            bot = meet_buf[crate::mat_idx(bot, x, n)];
            top = join_buf[crate::mat_idx(top, x, n)];
        }
        Ok(Self {
            poset,
            join_table: &join_buf[..nn],
            meet_table: &meet_buf[..nn],
            bottom: bot,
            top,
        })
    }

    /// Underlying validated [`Poset`].
    #[must_use]
    pub const fn poset(&self) -> Poset<'a> {
        self.poset
    }

    /// Carrier cardinality $n$.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.poset.len()
    }

    /// Returns `true` when the lattice is empty (always `false` for valid `FiniteLattice`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.poset.is_empty()
    }

    /// Checked join $a \lor b$.
    pub fn try_join(&self, a: usize, b: usize) -> LogicResult<usize> {
        let n = self.len();
        if a >= n || b >= n {
            return Err(LogicOrderError::DimensionMismatch {
                expected: n,
                actual: a.max(b),
            });
        }
        Ok(self.join_table[crate::mat_idx(a, b, n)])
    }

    /// Checked meet $a \land b$.
    pub fn try_meet(&self, a: usize, b: usize) -> LogicResult<usize> {
        let n = self.len();
        if a >= n || b >= n {
            return Err(LogicOrderError::DimensionMismatch {
                expected: n,
                actual: a.max(b),
            });
        }
        Ok(self.meet_table[crate::mat_idx(a, b, n)])
    }

    /// Verifies the distributive law $\forall a,b,c:\; a \land (b \lor c) = (a \land b) \lor (a \land c)$.
    pub fn verify_distributive(&self) -> LogicResult<()> {
        use crate::mat_idx;
        let n = self.len();
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    let bc = self.join_table[mat_idx(b, c, n)];
                    let lhs = self.meet_table[mat_idx(a, bc, n)];
                    let ab = self.meet_table[mat_idx(a, b, n)];
                    let ac = self.meet_table[mat_idx(a, c, n)];
                    let rhs = self.join_table[mat_idx(ab, ac, n)];
                    if lhs != rhs {
                        return Err(LogicOrderError::NotDistributive { a, b, c });
                    }
                }
            }
        }
        Ok(())
    }
}

impl Lattice for FiniteLattice<'_> {
    type Elem = usize;

    fn join(&self, a: &usize, b: &usize) -> usize {
        let n = self.len();
        if *a < n && *b < n {
            self.join_table[crate::mat_idx(*a, *b, n)]
        } else {
            self.top
        }
    }

    fn meet(&self, a: &usize, b: &usize) -> usize {
        let n = self.len();
        if *a < n && *b < n {
            self.meet_table[crate::mat_idx(*a, *b, n)]
        } else {
            self.bottom
        }
    }
}

impl BoundedLattice for FiniteLattice<'_> {
    fn bottom(&self) -> usize {
        self.bottom
    }

    fn top(&self) -> usize {
        self.top
    }
}

impl CompleteLattice for FiniteLattice<'_> {}
