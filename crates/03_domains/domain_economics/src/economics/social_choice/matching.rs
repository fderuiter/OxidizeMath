//! Gale-Shapley (1962) deferred-acceptance two-sided stable matching.
// [cite:economics]

use crate::error::SocialChoiceError;
use std::collections::VecDeque;

/// Result of a two-sided Gale-Shapley stable matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StableMatching {
    /// `proposer_partner[p]` is the matched receiver for proposer `p`.
    pub proposer_partner: Vec<usize>,
    /// `receiver_partner[r]` is the matched proposer for receiver `r`.
    pub receiver_partner: Vec<usize>,
}

fn validate_preference_table(prefs: &[Vec<usize>], n: usize) -> Result<(), SocialChoiceError> {
    if prefs.len() != n {
        return Err(SocialChoiceError::InvalidProfile {
            reason: "preference table row count does not match market size",
        });
    }
    for row in prefs {
        if row.len() != n {
            return Err(SocialChoiceError::InvalidProfile {
                reason: "preference list must be a complete permutation",
            });
        }
        let mut seen = vec![false; n];
        for &id in row {
            if id >= n || seen[id] {
                return Err(SocialChoiceError::InvalidProfile {
                    reason: "preference list contains duplicate or out-of-range index",
                });
            }
            seen[id] = true;
        }
    }
    Ok(())
}

/// Runs the proposer-optimal Gale-Shapley deferred-acceptance algorithm on two sides of size `n`.
pub fn gale_shapley(
    proposer_prefs: &[Vec<usize>],
    receiver_prefs: &[Vec<usize>],
) -> Result<StableMatching, SocialChoiceError> {
    let n = proposer_prefs.len();
    if n == 0 {
        return Err(SocialChoiceError::EmptyProfile {
            reason: "market size must be at least 1",
        });
    }
    validate_preference_table(proposer_prefs, n)?;
    validate_preference_table(receiver_prefs, n)?;

    let mut receiver_rank = vec![vec![0_usize; n]; n];
    for r in 0..n {
        for (pos, &p) in receiver_prefs[r].iter().enumerate() {
            receiver_rank[r][p] = pos;
        }
    }

    let mut next_proposal = vec![0_usize; n];
    let mut receiver_match: Vec<Option<usize>> = vec![None; n];
    let mut proposer_match = vec![0_usize; n];
    let mut free: VecDeque<usize> = (0..n).collect();

    while let Some(p) = free.pop_front() {
        let r = proposer_prefs[p][next_proposal[p]];
        next_proposal[p] += 1;
        match receiver_match[r] {
            None => {
                receiver_match[r] = Some(p);
                proposer_match[p] = r;
            }
            Some(curr_p) => {
                if receiver_rank[r][p] < receiver_rank[r][curr_p] {
                    receiver_match[r] = Some(p);
                    proposer_match[p] = r;
                    free.push_back(curr_p);
                } else {
                    free.push_back(p);
                }
            }
        }
    }

    let receiver_partner: Vec<usize> = receiver_match.into_iter().map(Option::unwrap).collect();
    Ok(StableMatching {
        proposer_partner: proposer_match,
        receiver_partner,
    })
}

/// Verifies that a matching has zero blocking pairs with respect to `proposer_prefs` and `receiver_prefs`.
#[must_use]
pub fn is_stable_matching(
    matching: &StableMatching,
    proposer_prefs: &[Vec<usize>],
    receiver_prefs: &[Vec<usize>],
) -> bool {
    let n = proposer_prefs.len();
    if matching.proposer_partner.len() != n || matching.receiver_partner.len() != n {
        return false;
    }
    let mut p_rank = vec![vec![0_usize; n]; n];
    let mut r_rank = vec![vec![0_usize; n]; n];
    for i in 0..n {
        for (pos, &r) in proposer_prefs[i].iter().enumerate() {
            p_rank[i][r] = pos;
        }
        for (pos, &p) in receiver_prefs[i].iter().enumerate() {
            r_rank[i][p] = pos;
        }
    }
    for p in 0..n {
        let matched_r = matching.proposer_partner[p];
        for r in 0..n {
            if r == matched_r {
                continue;
            }
            let matched_p = matching.receiver_partner[r];
            if p_rank[p][r] < p_rank[p][matched_r] && r_rank[r][p] < r_rank[r][matched_p] {
                return false;
            }
        }
    }
    true
}
