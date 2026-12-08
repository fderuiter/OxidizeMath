// [cite:cs]
//! Quorum systems: majority, grid, intersection/minimality verification, and availability.
//!
//! # Mathematical Definition
//!
//! A quorum system $\mathcal{Q} \subseteq 2^U$ over a universe $U = \{0, \dots, N-1\}$ satisfies
//! the **intersection property** iff $\forall Q_1, Q_2 \in \mathcal{Q},\; Q_1 \cap Q_2 \neq \emptyset$,
//! and is **minimal** (an antichain) iff no quorum is a strict subset of another.
//! Under independent node availability $p \in [0, 1]$, system availability is
//! $$F_{\mathcal{Q}}(p) = \sum_{\substack{S \subseteq U \\ \exists Q \in \mathcal{Q}:\; Q \subseteq S}} p^{|S|}(1 - p)^{N - |S|}.$$
//!
//! # Algorithm
//!
//! Quorums are stored as compact 64-bit masks (`u64`), enabling $O(1)$ bitwise intersection
//! and subset tests. Majority quorums enumerate $\binom{N}{\lfloor N/2 \rfloor + 1}$ masks
//! for small $N$, grid quorums build full-row-plus-full-column masks, and exact availability
//! sums over all $2^N$ node-availability states for $N \le 20$ (with closed-form binomial
//! evaluation available for arbitrary $N$ majority systems).
//!
//! # Complexity
//!
//! - `has_intersection_property` / `is_minimal`: $O(|\mathcal{Q}|^2)$ bitwise operations.
//! - `availability`: $O(2^N |\mathcal{Q}|)$ for $N \le 20$.
//! - `majority_availability`: $O(N)$ time, $O(1)$ space.
//!
//! # Examples
//!
//! ```rust
//! # use domain_cs::__doctest_facade as oxidizemath;
//! use oxidizemath::cs::systems::QuorumSystem;
//!
//! let q = QuorumSystem::grid(3, 3).expect("3x3 grid quorum");
//! assert!(q.has_intersection_property());
//! assert!(q.is_minimal());
//! assert!(QuorumSystem::read_write_intersects(5, 3, 3).expect("valid R/W"));
//! ```

use crate::error::SystemsError;

const MAX_NODES: usize = 64;
const MAX_EXACT_ENUM_NODES: usize = 20;

/// Bitmask-backed quorum system over up to 64 nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumSystem {
    num_nodes: usize,
    quorums: Vec<u64>,
}

impl QuorumSystem {
    /// Constructs a quorum system from explicit node bitmasks.
    #[verified_engine::verified]
    pub fn new(num_nodes: usize, quorums: Vec<u64>) -> Result<Self, SystemsError> {
        if num_nodes == 0 || num_nodes > MAX_NODES {
            return Err(SystemsError::InvalidParameter {
                name: "num_nodes",
                value: num_nodes as f64,
            });
        }
        if quorums.is_empty() {
            return Err(SystemsError::InvalidParameter {
                name: "num_quorums",
                value: 0.0,
            });
        }
        let valid_mask = if num_nodes == 64 {
            u64::MAX
        } else {
            (1_u64 << num_nodes) - 1
        };
        for &mask in &quorums {
            if mask == 0 || (mask & !valid_mask) != 0 {
                return Err(SystemsError::InvalidParameter {
                    name: "quorum_mask",
                    value: mask as f64,
                });
            }
            debug_assert!(mask.count_ones() as usize <= num_nodes);
        }
        Ok(Self { num_nodes, quorums })
    }

    /// Generates the minimal majority quorum system of size $\lfloor N/2 \rfloor + 1$ for $N \le 20$.
    pub fn majority(num_nodes: usize) -> Result<Self, SystemsError> {
        if num_nodes == 0 || num_nodes > MAX_EXACT_ENUM_NODES {
            return Err(SystemsError::InvalidParameter {
                name: "num_nodes",
                value: num_nodes as f64,
            });
        }
        let k = num_nodes / 2 + 1;
        let mut quorums = Vec::new();
        enumerate_combinations(num_nodes, k, 0, 0, &mut quorums);
        Self::new(num_nodes, quorums)
    }

    /// Generates a grid quorum system ($R \times C$ nodes) where each quorum is one full row
    /// union one full column (size $R + C - 1$).
    pub fn grid(rows: usize, cols: usize) -> Result<Self, SystemsError> {
        let num_nodes = rows.saturating_mul(cols);
        if rows == 0 || cols == 0 || num_nodes > MAX_NODES {
            return Err(SystemsError::InvalidParameter {
                name: "grid_nodes",
                value: num_nodes as f64,
            });
        }
        let mut quorums = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let mut row_mask = 0_u64;
            for c in 0..cols {
                row_mask |= 1_u64 << (r * cols + c);
            }
            for c in 0..cols {
                let mut col_mask = 0_u64;
                for rr in 0..rows {
                    col_mask |= 1_u64 << (rr * cols + c);
                }
                quorums.push(row_mask | col_mask);
            }
        }
        Self::new(num_nodes, quorums)
    }

    /// Returns the universe size $N$.
    #[must_use]
    pub const fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the slice of quorum bitmasks.
    #[must_use]
    pub fn quorums(&self) -> &[u64] {
        &self.quorums
    }

    /// Checks whether every pair of quorums has non-empty intersection ($Q_1 \cap Q_2 \ne \emptyset$).
    #[must_use]
    #[verified_engine::verified]
    pub fn has_intersection_property(&self) -> bool {
        for i in 0..self.quorums.len() {
            for j in i..self.quorums.len() {
                if (self.quorums[i] & self.quorums[j]) == 0 {
                    return false;
                }
            }
        }
        true
    }

    /// Checks whether the quorum family is an antichain (no quorum is a strict subset of another).
    #[must_use]
    #[verified_engine::verified]
    pub fn is_minimal(&self) -> bool {
        for i in 0..self.quorums.len() {
            for j in 0..self.quorums.len() {
                if i == j {
                    continue;
                }
                let qi = self.quorums[i];
                let qj = self.quorums[j];
                if (qi & qj) == qi && qi != qj {
                    return false;
                }
            }
        }
        true
    }

    /// Checks Gifford's read/write quorum intersection criteria: $R + W > N$ and $2W > N$.
    #[verified_engine::verified]
    pub fn read_write_intersects(
        num_nodes: usize,
        read_size: usize,
        write_size: usize,
    ) -> Result<bool, SystemsError> {
        if num_nodes == 0 {
            return Err(SystemsError::InvalidParameter {
                name: "num_nodes",
                value: 0.0,
            });
        }
        if read_size == 0 || read_size > num_nodes {
            return Err(SystemsError::InvalidParameter {
                name: "read_size",
                value: read_size as f64,
            });
        }
        if write_size == 0 || write_size > num_nodes {
            return Err(SystemsError::InvalidParameter {
                name: "write_size",
                value: write_size as f64,
            });
        }
        Ok(read_size + write_size > num_nodes && 2 * write_size > num_nodes)
    }

    /// Computes exact system availability $F_{\mathcal{Q}}(p)$ by summing over all $2^N$ states ($N \le 20$).
    #[verified_engine::verified]
    pub fn availability(&self, node_up_prob: f64) -> Result<f64, SystemsError> {
        if !node_up_prob.is_finite() || !(0.0..=1.0).contains(&node_up_prob) {
            return Err(SystemsError::InvalidParameter {
                name: "node_up_prob",
                value: node_up_prob,
            });
        }
        if self.num_nodes > MAX_EXACT_ENUM_NODES {
            return Err(SystemsError::InvalidParameter {
                name: "num_nodes",
                value: self.num_nodes as f64,
            });
        }
        let total_states = 1_u64 << self.num_nodes;
        let q_fail = 1.0 - node_up_prob;
        let mut avail = 0.0;
        for state in 0..total_states {
            if self.quorums.iter().any(|&q| (q & !state) == 0) {
                let up = state.count_ones() as i32;
                let down = (self.num_nodes as i32) - up;
                avail += node_up_prob.powi(up) * q_fail.powi(down);
            }
        }
        debug_assert!((-1e-12..=1.0 + 1e-12).contains(&avail));
        Ok(avail)
    }

    /// Computes exact availability of an $N$-node majority quorum system in $O(N)$ time.
    #[verified_engine::verified]
    pub fn majority_availability(num_nodes: usize, node_up_prob: f64) -> Result<f64, SystemsError> {
        if num_nodes == 0 {
            return Err(SystemsError::InvalidParameter {
                name: "num_nodes",
                value: 0.0,
            });
        }
        if !node_up_prob.is_finite() || !(0.0..=1.0).contains(&node_up_prob) {
            return Err(SystemsError::InvalidParameter {
                name: "node_up_prob",
                value: node_up_prob,
            });
        }
        let threshold = num_nodes / 2 + 1;
        let mut prob = 0.0;
        let mut binom = 1.0_f64;
        for k in 0..=num_nodes {
            if k >= threshold {
                let term = binom
                    * node_up_prob.powi(k as i32)
                    * (1.0 - node_up_prob).powi((num_nodes - k) as i32);
                prob += term;
            }
            if k < num_nodes {
                binom *= (num_nodes - k) as f64 / (k + 1) as f64;
            }
        }
        debug_assert!((-1e-12..=1.0 + 1e-12).contains(&prob));
        Ok(prob)
    }
}

fn enumerate_combinations(n: usize, k: usize, start: usize, current_mask: u64, out: &mut Vec<u64>) {
    if k == 0 {
        out.push(current_mask);
        return;
    }
    if start + k > n {
        return;
    }
    for i in start..=(n - k) {
        enumerate_combinations(n, k - 1, i + 1, current_mask | (1_u64 << i), out);
    }
}
