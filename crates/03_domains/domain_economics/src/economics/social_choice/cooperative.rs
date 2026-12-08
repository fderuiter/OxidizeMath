//! Exact Shapley value calculator for cooperative transferable-utility (`TU`) games.
// [cite:economics]

use crate::error::SocialChoiceError;

const MAX_SHAPLEY_PLAYERS: usize = 20;

/// Computes exact Shapley values $\phi_i(v)$ for an `n_players`-player cooperative game
/// given characteristic function `coalition_values` of length `1 << n_players`:
/// $$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n - |S| - 1)!}{n!} \bigl(v(S \cup \{i\}) - v(S)\bigr).$$
pub fn shapley_values(
    n_players: usize,
    coalition_values: &[f64],
) -> Result<Vec<f64>, SocialChoiceError> {
    if n_players == 0 {
        return Err(SocialChoiceError::EmptyProfile {
            reason: "cooperative game must have at least one player",
        });
    }
    if n_players > MAX_SHAPLEY_PLAYERS {
        return Err(SocialChoiceError::TooManyPlayers {
            players: n_players,
            max_players: MAX_SHAPLEY_PLAYERS,
        });
    }
    let n_masks = 1_usize << n_players;
    if coalition_values.len() != n_masks || coalition_values.iter().any(|v| !v.is_finite()) {
        return Err(SocialChoiceError::InvalidProfile {
            reason: "coalition_values length must equal 2^n_players with finite entries",
        });
    }

    let mut fact = vec![1.0_f64; n_players + 1];
    for k in 1..=n_players {
        fact[k] = fact[k - 1] * (k as f64);
    }
    let n_fact = fact[n_players];

    let mut weights = vec![0.0_f64; n_players];
    for s_size in 0..n_players {
        weights[s_size] = fact[s_size] * fact[n_players - 1 - s_size] / n_fact;
    }

    let mut phi = vec![0.0_f64; n_players];
    for (i, phi_i) in phi.iter_mut().enumerate() {
        let bit = 1_usize << i;
        let mut acc = 0.0_f64;
        for mask in 0..n_masks {
            if (mask & bit) == 0 {
                let s_size = mask.count_ones() as usize;
                let marginal = coalition_values[mask | bit] - coalition_values[mask];
                acc += weights[s_size] * marginal;
            }
        }
        *phi_i = acc;
    }
    Ok(phi)
}
