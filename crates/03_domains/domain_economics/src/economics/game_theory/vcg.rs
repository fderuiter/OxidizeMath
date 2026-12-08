//! Multi-item Vickrey-Clarke-Groves (`VCG`) Clarke pivot mechanism.
//!
//! Reference: Vickrey (1961), Clarke (1971), Groves (1973); Nisan et al. (2007),
//! *Algorithmic Game Theory*, Ch. 9.
// [cite:game_theory]

use crate::error::GameTheoryError;

/// Outcome of a multi-item `VCG` Clarke pivot auction.
#[derive(Debug, Clone, PartialEq)]
pub struct VcgOutcome {
    /// Assigned item index (`Some(item)`) or bundle bitmask (`usize`) for each bidder.
    pub allocation: Vec<usize>,
    /// Maximum achievable social welfare $W^* = \sum_i v_i(a^*)$.
    pub total_welfare: f64,
    /// Clarke pivot payments $p_i = W_{-i} - \sum_{j \ne i} v_j(a^*) \ge 0$.
    pub payments: Vec<f64>,
    /// Bidder quasilinear utilities $u_i = v_i(a^*) - p_i$.
    pub utilities: Vec<f64>,
}

/// Exact bitmask DP solving maximum-weight combinatorial allocation over `n_items <= 12` items,
/// optionally excluding `skip_bidder`.
fn solve_combinatorial_welfare(
    n_bidders: usize,
    n_items: usize,
    bundle_values: &[Vec<f64>],
    skip_bidder: Option<usize>,
) -> (f64, Vec<usize>) {
    let n_masks = 1_usize << n_items;
    let mut dp = vec![vec![f64::NEG_INFINITY; n_masks]; n_bidders + 1];
    let mut choice = vec![vec![0_usize; n_masks]; n_bidders + 1];
    dp[0][0] = 0.0;

    for i in 0..n_bidders {
        if skip_bidder == Some(i) {
            for mask in 0..n_masks {
                dp[i + 1][mask] = dp[i][mask];
                choice[i + 1][mask] = 0;
            }
            continue;
        }
        for mask in 0..n_masks {
            let prev = dp[i][mask];
            if !prev.is_finite() {
                continue;
            }
            let rem = (n_masks - 1) ^ mask;
            // Option 0: bidder i receives empty bundle
            if prev > dp[i + 1][mask] {
                dp[i + 1][mask] = prev;
                choice[i + 1][mask] = 0;
            }
            // Enumerate all non-empty submasks of remaining items
            let mut sub = rem;
            while sub > 0 {
                let val = prev + bundle_values[i][sub];
                let next_mask = mask | sub;
                if val > dp[i + 1][next_mask] {
                    dp[i + 1][next_mask] = val;
                    choice[i + 1][next_mask] = sub;
                }
                sub = (sub - 1) & rem;
            }
        }
    }

    let mut best_mask = 0_usize;
    let mut best_val = f64::NEG_INFINITY;
    for (mask, &val) in dp[n_bidders].iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_mask = mask;
        }
    }

    let mut alloc = vec![0_usize; n_bidders];
    let mut cur = best_mask;
    for i in (0..n_bidders).rev() {
        let b = choice[i + 1][cur];
        alloc[i] = b;
        cur ^= b;
    }
    (best_val, alloc)
}

/// Solves a multi-item combinatorial `VCG` auction with Clarke pivot payments:
/// $$x^* \in \arg\max_x \sum_{i} v_i(x_i), \qquad p_i = \max_{x} \sum_{j \ne i} v_j(x_j) - \sum_{j \ne i} v_j(x_j^*).$$
///
/// Each bidder `i` supplies a valuation slice `bundle_values[i]` of length `1 << n_items`
/// mapping bundle bitmask `mask` to valuation $v_i(\text{mask}) \ge 0$ (with `v_i(0) = 0`).
/// Reference: Vickrey (1961), Clarke (1971), Groves (1973, DOI `10.2307/1914085`),
/// and `docs/math_specs/game_theory.md`.
///
/// # Stability
/// Exact subset dynamic programming over bitmasks avoids floating-point pivoting instability
/// and clamps roundoff-negative Clarke payments at `0.0`.
///
/// # Domain of Validity
/// Requires at least one bidder, `1 <= n_items <= 12`, and finite non-negative bundle valuations.
pub fn solve_vcg_combinatorial(
    n_items: usize,
    bundle_values: &[Vec<f64>],
) -> Result<VcgOutcome, GameTheoryError> {
    let n_bidders = bundle_values.len();
    if n_bidders == 0 || n_items == 0 || n_items > 12 {
        return Err(GameTheoryError::InvalidParameter {
            name: "n_items".to_string(),
            value: n_items as f64,
        });
    }
    let expected_len = 1_usize << n_items;
    for row in bundle_values {
        if row.len() != expected_len || row.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(GameTheoryError::InvalidParameter {
                name: "bundle_values".to_string(),
                value: row.len() as f64,
            });
        }
    }

    let (total_welfare, allocation) =
        solve_combinatorial_welfare(n_bidders, n_items, bundle_values, None);
    let mut payments = Vec::with_capacity(n_bidders);
    let mut utilities = Vec::with_capacity(n_bidders);
    for i in 0..n_bidders {
        let vi_star = bundle_values[i][allocation[i]];
        let others_with_i = total_welfare - vi_star;
        let (w_minus_i, _) =
            solve_combinatorial_welfare(n_bidders, n_items, bundle_values, Some(i));
        let pay = (w_minus_i - others_with_i).max(0.0);
        payments.push(pay);
        utilities.push(vi_star - pay);
    }

    Ok(VcgOutcome {
        allocation,
        total_welfare,
        payments,
        utilities,
    })
}

/// Solves a unit-demand multi-item `VCG` auction where bidder `i` values item `j` at $v_{ij}$
/// (`valuations[i][j]`) and maximizes welfare $\max_\pi \sum_i v_{i,\pi(i)}$ with Clarke pivot
/// payments $p_i = W_{-i}^* - \sum_{j \ne i} v_{j, \pi^*(j)}$.
///
/// Reference: Groves (1973, DOI `10.2307/1914085`) and `docs/math_specs/game_theory.md`.
///
/// # Stability
/// Delegates to exact subset dynamic programming in [`solve_vcg_combinatorial`], guaranteeing
/// dominant-strategy incentive compatibility (`DSIC`) and individual rationality (`IR`).
///
/// # Domain of Validity
/// Requires a non-empty rectangular matrix of finite non-negative valuations with `1 <= n_items <= 12`.
pub fn solve_vcg_unit_demand(valuations: &[Vec<f64>]) -> Result<VcgOutcome, GameTheoryError> {
    if valuations.is_empty() || valuations[0].is_empty() || valuations[0].len() > 12 {
        return Err(GameTheoryError::InvalidParameter {
            name: "valuations".to_string(),
            value: valuations.len() as f64,
        });
    }
    let n_items = valuations[0].len();
    let n_masks = 1_usize << n_items;
    let mut bundles = Vec::with_capacity(valuations.len());
    for row in valuations {
        if row.len() != n_items {
            return Err(GameTheoryError::InvalidParameter {
                name: "valuations_row".to_string(),
                value: row.len() as f64,
            });
        }
        let mut b = vec![0.0_f64; n_masks];
        for (mask, slot) in b.iter_mut().enumerate().skip(1) {
            let mut best = 0.0_f64;
            for (j, &v) in row.iter().enumerate() {
                if (mask & (1 << j)) != 0 && v > best {
                    best = v;
                }
            }
            *slot = best;
        }
        bundles.push(b);
    }
    solve_vcg_combinatorial(n_items, &bundles)
}
