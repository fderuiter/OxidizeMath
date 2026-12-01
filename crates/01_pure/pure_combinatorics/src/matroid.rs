// [cite:pure_combinatorics]
//! Finite matroids (uniform, graphic, $\mathbb{F}_2$-linear), Rado-Edmonds greedy optimization,
//! and unweighted two-matroid intersection over `u64` ground sets ($|E| \le 64$).

use crate::error::{CombResult, CombinatoricsError};

/// Independence and rank oracle for a finite matroid $\mathcal{M} = (E, \mathcal{I})$ on $E = \{0, \dots, n-1\}$ ($n \le 64$).
pub trait Matroid {
    /// Ground set cardinality $|E| \le 64$.
    fn ground_size(&self) -> usize;

    /// Returns `true` iff subset bitmask `subset` belongs to $\mathcal{I}$.
    fn is_independent(&self, subset: u64) -> bool;

    /// Computes the matroid rank $r(S) = \max \{ |I| : I \subseteq S, I \in \mathcal{I} \}$.
    fn rank(&self, subset: u64) -> usize {
        let mut basis = 0u64;
        let n = self.ground_size();
        for e in 0..n {
            let bit = 1u64 << e;
            if (subset & bit) != 0 && self.is_independent(basis | bit) {
                basis |= bit;
            }
        }
        basis.count_ones() as usize
    }
}

/// Uniform matroid $U_{k, n}$ where $I \in \mathcal{I} \iff |I| \le k$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UniformMatroid {
    max_rank: usize,
    ground: usize,
}

impl UniformMatroid {
    /// Creates $U_{k, n}$ with $k \le n \le 64$.
    pub fn new(max_rank: usize, ground: usize) -> CombResult<Self> {
        if ground > 64 || max_rank > ground {
            return Err(CombinatoricsError::InvalidMatroidParameters);
        }
        Ok(Self { max_rank, ground })
    }
}

impl Matroid for UniformMatroid {
    fn ground_size(&self) -> usize {
        self.ground
    }

    fn is_independent(&self, subset: u64) -> bool {
        let mask = if self.ground == 64 {
            u64::MAX
        } else {
            (1u64 << self.ground) - 1
        };
        (subset & !mask) == 0 && (subset.count_ones() as usize) <= self.max_rank
    }

    fn rank(&self, subset: u64) -> usize {
        let mask = if self.ground == 64 {
            u64::MAX
        } else {
            (1u64 << self.ground) - 1
        };
        ((subset & mask).count_ones() as usize).min(self.max_rank)
    }
}

/// Graphic (cycle) matroid $M(G)$ over an undirected edge list ($|V| \le 64, |E| \le 64$).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicMatroid<'a> {
    num_vertices: usize,
    edges: &'a [(usize, usize)],
}

impl<'a> GraphicMatroid<'a> {
    /// Validates `num_vertices <= 64`, `edges.len() <= 64`, and endpoint bounds.
    pub fn new(num_vertices: usize, edges: &'a [(usize, usize)]) -> CombResult<Self> {
        if num_vertices > 64 || edges.len() > 64 {
            return Err(CombinatoricsError::InvalidMatroidParameters);
        }
        for &(u, v) in edges {
            if u >= num_vertices || v >= num_vertices {
                return Err(CombinatoricsError::IndexOutOfBounds {
                    index: u.max(v),
                    len: num_vertices,
                });
            }
        }
        Ok(Self {
            num_vertices,
            edges,
        })
    }
}

fn uf_find(parent: &mut [u8; 64], mut x: usize) -> usize {
    while usize::from(parent[x]) != x {
        let p = usize::from(parent[x]);
        parent[x] = parent[p];
        x = p;
    }
    x
}

impl Matroid for GraphicMatroid<'_> {
    fn ground_size(&self) -> usize {
        self.edges.len()
    }

    fn is_independent(&self, subset: u64) -> bool {
        let mut parent = [0u8; 64];
        for (i, slot) in parent.iter_mut().take(self.num_vertices).enumerate() {
            *slot = i as u8;
        }
        for (idx, &(u, v)) in self.edges.iter().enumerate() {
            if ((subset >> idx) & 1) != 0 {
                if u == v {
                    return false;
                }
                let ru = uf_find(&mut parent, u);
                let rv = uf_find(&mut parent, v);
                if ru == rv {
                    return false;
                }
                parent[rv] = ru as u8;
            }
        }
        true
    }
}

/// Binary linear (vector) matroid over $\mathbb{F}_2^m$ ($m \le 64, |E| \le 64$), where column `e` is a `u64` bit-vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryLinearMatroid<'a> {
    columns: &'a [u64],
}

impl<'a> BinaryLinearMatroid<'a> {
    /// Wraps up to 64 column bit-vectors over $\mathbb{F}_2$.
    pub fn new(columns: &'a [u64]) -> CombResult<Self> {
        if columns.len() > 64 {
            return Err(CombinatoricsError::InvalidMatroidParameters);
        }
        Ok(Self { columns })
    }
}

impl Matroid for BinaryLinearMatroid<'_> {
    fn ground_size(&self) -> usize {
        self.columns.len()
    }

    fn is_independent(&self, subset: u64) -> bool {
        let mut basis = [0u64; 64];
        let mut rank = 0usize;
        for (idx, &col) in self.columns.iter().enumerate() {
            if ((subset >> idx) & 1) != 0 {
                let mut v = col;
                for &b in &basis[..rank] {
                    let pivot = b.isolate_lowest_one();
                    if (v & pivot) != 0 {
                        v ^= b;
                    }
                }
                if v == 0 {
                    return false;
                }
                basis[rank] = v;
                rank += 1;
            }
        }
        true
    }
}

/// Solves the Rado-Edmonds maximum-weight independent set problem on a matroid $\mathcal{M}$:
/// $$\max_{I \in \mathcal{I}} \sum_{e \in I} w(e), \quad w(e) > 0$$
///
/// Reference: Edmonds (1971), "Matroids and the greedy algorithm", *Mathematical Programming* 1(1),
/// DOI: `10.1007/BF01584082`, and `docs/math_specs/pure_math.md`.
///
/// # Stability
/// Exact combinatorial optimality guaranteed by the matroid exchange axiom; insertion-sorts indices
/// stably by non-increasing finite weight.
///
/// # Domain of Validity
/// Any valid [`Matroid`] with `weights.len() >= m.ground_size()`, `order_scratch.len() >= m.ground_size()`,
/// and finite `f64` weights (non-positive elements are skipped since $\emptyset \in \mathcal{I}$).
pub fn solve_matroid_greedy<M: Matroid>(
    matroid: &M,
    weights: &[f64],
    order_scratch: &mut [usize],
) -> CombResult<(u64, f64)> {
    let n = matroid.ground_size();
    if weights.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: weights.len(),
        });
    }
    if order_scratch.len() < n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: n,
            available: order_scratch.len(),
        });
    }
    for (i, slot) in order_scratch.iter_mut().take(n).enumerate() {
        *slot = i;
    }
    for i in 1..n {
        let key = order_scratch[i];
        let mut j = i;
        while j > 0 && weights[order_scratch[j - 1]] < weights[key] {
            order_scratch[j] = order_scratch[j - 1];
            j -= 1;
        }
        order_scratch[j] = key;
    }
    let mut indep = 0u64;
    let mut total = 0.0;
    for &e in &order_scratch[..n] {
        if weights[e] > 0.0 {
            let cand = indep | (1u64 << e);
            if matroid.is_independent(cand) {
                indep = cand;
                total += weights[e];
            }
        }
    }
    Ok((indep, total))
}

/// Computes a maximum-cardinality common independent set $I \in \mathcal{I}_1 \cap \mathcal{I}_2$ via
/// Edmonds' unweighted matroid intersection augmenting-path theorem:
/// $$\max_{I \in \mathcal{I}_1 \cap \mathcal{I}_2} |I| = \min_{U \subseteq E} \bigl(r_1(U) + r_2(E \setminus U)\bigr)$$
///
/// Reference: Edmonds (1970), "Submodular functions, matroids, and certain polyhedra", and Lawler (1975),
/// *Mathematics of Operations Research*, DOI: `10.1287/moor.1.4.331`, `docs/math_specs/pure_math.md`.
///
/// # Stability
/// Shortest-path BFS in the exchange digraph avoids shortcut chord cycles and augments $|I|$ by 1 per phase
/// in at most $|E|$ phases.
///
/// # Domain of Validity
/// Any two [`Matroid`] instances over the same ground set size $n \le 64$.
pub fn solve_matroid_intersection<M1: Matroid, M2: Matroid>(m1: &M1, m2: &M2) -> CombResult<u64> {
    let n = m1.ground_size();
    if n != m2.ground_size() || n > 64 {
        return Err(CombinatoricsError::InvalidMatroidParameters);
    }
    let mut current = 0u64;
    while let Some(next) = augment_intersection_once(m1, m2, n, current) {
        current = next;
    }
    Ok(current)
}

fn augment_intersection_once<M1: Matroid, M2: Matroid>(
    m1: &M1,
    m2: &M2,
    n: usize,
    indep: u64,
) -> Option<u64> {
    let mut x1 = 0u64;
    let mut x2 = 0u64;
    for y in 0..n {
        let bit = 1u64 << y;
        if (indep & bit) == 0 {
            if m1.is_independent(indep | bit) {
                x1 |= bit;
            }
            if m2.is_independent(indep | bit) {
                x2 |= bit;
            }
        }
    }
    let direct = x1 & x2;
    if direct != 0 {
        return Some(indep | (1u64 << direct.trailing_zeros()));
    }
    bfs_exchange_augment(m1, m2, n, indep, x1, x2)
}

/// Alias for [`BinaryLinearMatroid`] representing a finite $\mathbb{F}_2$-linear vector matroid.
pub type LinearMatroid<'a> = BinaryLinearMatroid<'a>;

fn bfs_exchange_augment<M1: Matroid, M2: Matroid>(
    m1: &M1,
    m2: &M2,
    n: usize,
    indep: u64,
    x1: u64,
    x2: u64,
) -> Option<u64> {
    let mut state = ExchangeBfs {
        visited: x1,
        pred: [u8::MAX; 64],
        queue: [0u8; 64],
        tail: 0,
    };
    for e in 0..n {
        if ((x1 >> e) & 1) != 0 {
            state.queue[state.tail] = e as u8;
            state.tail += 1;
        }
    }
    let mut head = 0usize;
    let mut target = None;
    while head < state.tail {
        let u = usize::from(state.queue[head]);
        head += 1;
        if ((x2 >> u) & 1) != 0 {
            target = Some(u);
            break;
        }
        state.enqueue_neighbors(m1, m2, n, indep, u);
    }
    let mut cur = target?;
    let mut next_indep = indep;
    loop {
        next_indep ^= 1u64 << cur;
        let p = state.pred[cur];
        if p == u8::MAX {
            break;
        }
        cur = usize::from(p);
    }
    Some(next_indep)
}

struct ExchangeBfs {
    visited: u64,
    pred: [u8; 64],
    queue: [u8; 64],
    tail: usize,
}

impl ExchangeBfs {
    fn enqueue_neighbors<M1: Matroid, M2: Matroid>(
        &mut self,
        m1: &M1,
        m2: &M2,
        n: usize,
        indep: u64,
        u: usize,
    ) {
        let u_in_i = ((indep >> u) & 1) != 0;
        for v in 0..n {
            let v_bit = 1u64 << v;
            if (self.visited & v_bit) != 0 {
                continue;
            }
            let v_in_i = (indep & v_bit) != 0;
            let has_arc = if u_in_i && !v_in_i {
                m1.is_independent((indep & !(1u64 << u)) | v_bit)
            } else if !u_in_i && v_in_i {
                m2.is_independent((indep & !v_bit) | (1u64 << u))
            } else {
                false
            };
            if has_arc {
                self.visited |= v_bit;
                self.pred[v] = u as u8;
                self.queue[self.tail] = v as u8;
                self.tail += 1;
            }
        }
    }
}
