// [cite:pure_combinatorics]
//! Step-bounded 2-coloring Ramsey witness search and Steiner / $(v, b, r, k, \lambda)$-BIBD block designs.

use crate::error::{CombResult, CombinatoricsError};

/// Outcome of a step-bounded 2-edge-coloring search on $K_n$ avoiding red $K_s$ and blue $K_t$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RamseyWitnessOutcome {
    /// Found a valid 2-coloring (written into `red_adj_out` as `n` vertex adjacency bitmasks) avoiding red $K_s$ and blue $K_t$.
    ColoringFound {
        /// Number of backtracking decision steps visited.
        steps: usize,
    },
    /// Exhaustively proved no $(s, t)$-free 2-coloring of $K_n$ exists, certifying $R(s, t) \le n$.
    ExhaustedUnsat {
        /// Total backtracking steps explored.
        steps: usize,
    },
}

/// Checks whether the symmetric 2-coloring of $K_n$ given by `red_adj[0..n]` (`u16` bitmasks)
/// contains neither a red $K_s$ nor a blue $K_t$ ($n \le 16$).
pub fn is_ramsey_coloring_valid(
    n: usize,
    red_s: usize,
    blue_t: usize,
    red_adj: &[u16],
) -> CombResult<bool> {
    if n > 16 || red_adj.len() < n || red_s < 2 || blue_t < 2 {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: red_adj.len(),
        });
    }
    let full = if n == 16 { u16::MAX } else { (1u16 << n) - 1 };
    let mut blue_adj = [0u16; 16];
    for u in 0..n {
        blue_adj[u] = (!red_adj[u]) & full & !(1u16 << u);
    }
    Ok(!has_clique_of_size(n, red_adj, red_s) && !has_clique_of_size(n, &blue_adj, blue_t))
}

fn has_clique_of_size(n: usize, adj: &[u16], target: usize) -> bool {
    let full = if n == 16 { u16::MAX } else { (1u16 << n) - 1 };
    clique_dfs(adj, full, 0, target)
}

fn clique_dfs(adj: &[u16], mut candidates: u16, chosen: usize, target: usize) -> bool {
    if chosen >= target {
        return true;
    }
    if (candidates.count_ones() as usize) + chosen < target {
        return false;
    }
    while candidates != 0 {
        let v = candidates.trailing_zeros() as usize;
        let bit = 1u16 << v;
        candidates &= !bit;
        if clique_dfs(adj, candidates & adj[v], chosen + 1, target) {
            return true;
        }
    }
    false
}

/// Searches for a 2-coloring of $K_n$ ($n \le 12$) avoiding monochromatic red $K_s$ and blue $K_t$
/// within at most `max_steps` backtracking nodes.
pub fn find_ramsey_coloring(
    n: usize,
    red_s: usize,
    blue_t: usize,
    max_steps: usize,
    red_adj_out: &mut [u16],
) -> CombResult<RamseyWitnessOutcome> {
    if n > 12 || red_s < 2 || blue_t < 2 {
        return Err(CombinatoricsError::InsufficientVertices {
            count: n,
            min_required: 2,
        });
    }
    if red_adj_out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: red_adj_out.len(),
        });
    }
    red_adj_out[..n].fill(0);
    let mut edges = [(0u8, 0u8); 66];
    let mut m = 0usize;
    for u in 0..n {
        for v in (u + 1)..n {
            edges[m] = (u as u8, v as u8);
            m += 1;
        }
    }
    let mut blue_adj = [0u16; 12];
    let mut steps = 0usize;
    let mut ctx = RamseySearchCtx {
        edges: &edges[..m],
        red_s,
        blue_t,
        max_steps,
        steps: &mut steps,
        red_adj: &mut red_adj_out[..n],
        blue_adj: &mut blue_adj[..n],
    };
    match ramsey_backtrack(&mut ctx, 0)? {
        true => Ok(RamseyWitnessOutcome::ColoringFound { steps }),
        false => Ok(RamseyWitnessOutcome::ExhaustedUnsat { steps }),
    }
}

struct RamseySearchCtx<'a> {
    edges: &'a [(u8, u8)],
    red_s: usize,
    blue_t: usize,
    max_steps: usize,
    steps: &'a mut usize,
    red_adj: &'a mut [u16],
    blue_adj: &'a mut [u16],
}

fn ramsey_backtrack(ctx: &mut RamseySearchCtx<'_>, edge_idx: usize) -> CombResult<bool> {
    if edge_idx == ctx.edges.len() {
        return Ok(true);
    }
    if *ctx.steps >= ctx.max_steps {
        return Err(CombinatoricsError::StepLimitExceeded {
            max_steps: ctx.max_steps,
        });
    }
    *ctx.steps += 1;
    let (u, v) = (
        usize::from(ctx.edges[edge_idx].0),
        usize::from(ctx.edges[edge_idx].1),
    );
    let (bu, bv) = (1u16 << u, 1u16 << v);
    if !clique_dfs(ctx.red_adj, ctx.red_adj[u] & ctx.red_adj[v], 2, ctx.red_s) {
        ctx.red_adj[u] |= bv;
        ctx.red_adj[v] |= bu;
        if ramsey_backtrack(ctx, edge_idx + 1)? {
            return Ok(true);
        }
        ctx.red_adj[u] &= !bv;
        ctx.red_adj[v] &= !bu;
    }
    if edge_idx > 0
        && !clique_dfs(
            ctx.blue_adj,
            ctx.blue_adj[u] & ctx.blue_adj[v],
            2,
            ctx.blue_t,
        )
    {
        ctx.blue_adj[u] |= bv;
        ctx.blue_adj[v] |= bu;
        if ramsey_backtrack(ctx, edge_idx + 1)? {
            return Ok(true);
        }
        ctx.blue_adj[u] &= !bv;
        ctx.blue_adj[v] &= !bu;
    }
    Ok(false)
}

/// Parameters $(v, b, r, k, \lambda)$ of a Balanced Incomplete Block Design (BIBD).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BibdParams {
    /// Number of points $v$.
    pub v: usize,
    /// Number of blocks $b$.
    pub b: usize,
    /// Replication number $r$ (blocks containing each point).
    pub r: usize,
    /// Uniform block size $k$.
    pub k: usize,
    /// Pairwise coincidence index $\lambda$.
    pub lambda: usize,
}

/// Validated Balanced Incomplete Block Design over $V = \{0, \dots, v - 1\}$ ($v \le 64$) stored as `u64` block bitmasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDesign<'a> {
    params: BibdParams,
    blocks: &'a [u64],
}

impl<'a> BlockDesign<'a> {
    /// Verifies all $(v, b, r, k, \lambda)$-BIBD axioms on `blocks` ($2 \le k < v \le 64$).
    pub fn validate_bibd(v: usize, k: usize, lambda: usize, blocks: &'a [u64]) -> CombResult<Self> {
        if !(3..=64).contains(&v) || k < 2 || k >= v || blocks.is_empty() {
            return Err(CombinatoricsError::InvalidBlockDesign {
                reason: "require 2 <= k < v <= 64 and non-empty block list",
            });
        }
        let valid_mask = if v == 64 { u64::MAX } else { (1u64 << v) - 1 };
        for &blk in blocks {
            if (blk & !valid_mask) != 0 || (blk.count_ones() as usize) != k {
                return Err(CombinatoricsError::InvalidBlockDesign {
                    reason: "block out of point range or size != k",
                });
            }
        }
        let r = verify_replication_and_pairs(v, lambda, blocks)?;
        Ok(Self {
            params: BibdParams {
                v,
                b: blocks.len(),
                r,
                k,
                lambda,
            },
            blocks,
        })
    }

    /// Validated BIBD parameter tuple $(v, b, r, k, \lambda)$.
    #[must_use]
    pub const fn params(&self) -> BibdParams {
        self.params
    }

    /// Underlying slice of `b` block bitmasks.
    #[must_use]
    pub const fn blocks(&self) -> &'a [u64] {
        self.blocks
    }

    /// Returns `true` iff this BIBD is symmetric ($v = b$ and $r = k$), satisfying Fisher's equality.
    #[must_use]
    pub const fn is_symmetric(&self) -> bool {
        self.params.v == self.params.b
    }

    /// Returns `true` iff this BIBD is a Steiner system $S(2, k, v)$ ($\lambda = 1$).
    #[must_use]
    pub const fn is_steiner_two_design(&self) -> bool {
        self.params.lambda == 1
    }
}

fn verify_replication_and_pairs(v: usize, lambda: usize, blocks: &[u64]) -> CombResult<usize> {
    let mut expected_r = None;
    for p in 0..v {
        let bit = 1u64 << p;
        let deg = blocks.iter().filter(|&&b| (b & bit) != 0).count();
        match expected_r {
            None => expected_r = Some(deg),
            Some(r) if r != deg => {
                return Err(CombinatoricsError::InvalidBlockDesign {
                    reason: "non-uniform point replication count r",
                });
            }
            Some(_) => {}
        }
        for q in (p + 1)..v {
            let pair = bit | (1u64 << q);
            let together = blocks.iter().filter(|&&b| (b & pair) == pair).count();
            if together != lambda {
                return Err(CombinatoricsError::InvalidBlockDesign {
                    reason: "pair coincidence count does not equal lambda",
                });
            }
        }
    }
    Ok(expected_r.unwrap_or(0))
}

/// Canonical 7 lines of the Fano projective plane $\mathrm{PG}(2, 2)$, forming a symmetric
/// Steiner triple system $\mathrm{STS}(7)$ / $(7, 7, 3, 3, 1)$-BIBD via cyclic difference set $\{0, 1, 3\} \pmod 7$.
pub const FANO_PLANE_BLOCKS: [u64; 7] = [
    (1 << 0) | (1 << 1) | (1 << 3),
    (1 << 1) | (1 << 2) | (1 << 4),
    (1 << 2) | (1 << 3) | (1 << 5),
    (1 << 3) | (1 << 4) | (1 << 6),
    (1 << 4) | (1 << 5) | (1 << 0),
    (1 << 5) | (1 << 6) | (1 << 1),
    (1 << 6) | (1 << 0) | (1 << 2),
];

/// Returns the validated Fano plane $(7, 7, 3, 3, 1)$-BIBD ($\mathrm{STS}(7)$).
pub fn fano_plane_bibd() -> CombResult<BlockDesign<'static>> {
    BlockDesign::validate_bibd(7, 3, 1, &FANO_PLANE_BLOCKS)
}

/// Canonical 12 lines of the affine plane $\mathrm{AG}(2, 3)$, forming a $(9, 12, 4, 3, 1)$ Steiner triple system $\mathrm{STS}(9)$.
pub const AFFINE_PLANE_AG23_BLOCKS: [u64; 12] = [
    (1 << 0) | (1 << 1) | (1 << 2),
    (1 << 3) | (1 << 4) | (1 << 5),
    (1 << 6) | (1 << 7) | (1 << 8),
    (1 << 0) | (1 << 3) | (1 << 6),
    (1 << 1) | (1 << 4) | (1 << 7),
    (1 << 2) | (1 << 5) | (1 << 8),
    (1 << 0) | (1 << 4) | (1 << 8),
    (1 << 1) | (1 << 5) | (1 << 6),
    (1 << 2) | (1 << 3) | (1 << 7),
    (1 << 0) | (1 << 5) | (1 << 7),
    (1 << 1) | (1 << 3) | (1 << 8),
    (1 << 2) | (1 << 4) | (1 << 6),
];

/// Returns the validated affine plane $\mathrm{AG}(2, 3)$ $(9, 12, 4, 3, 1)$-BIBD ($\mathrm{STS}(9)$).
pub fn affine_plane_sts9() -> CombResult<BlockDesign<'static>> {
    BlockDesign::validate_bibd(9, 3, 1, &AFFINE_PLANE_AG23_BLOCKS)
}
