//! Ranked-choice voting rules: Condorcet pairwise matrices, Schulze beatpaths,
//! Borda counts, and Instant-Runoff Voting (`IRV`).
// [cite:economics]

use crate::error::SocialChoiceError;

/// Result of a Borda count election.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BordaResult {
    /// Borda score for each candidate `0..n_candidates`.
    pub scores: Vec<usize>,
    /// Winning candidate index (lowest index breaks exact ties).
    pub winner: usize,
}

/// Result of an Instant-Runoff Voting (`IRV`) election.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrvResult {
    /// Winning candidate index.
    pub winner: usize,
    /// Sequence of eliminated candidate indices in order of elimination.
    pub elimination_order: Vec<usize>,
    /// Per-round first-choice vote counts.
    pub round_tallies: Vec<Vec<usize>>,
}

/// Result of a Schulze beatpath election.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchulzeResult {
    /// Pairwise defeat matrix `d[i][j]` = voters preferring candidate `i` over `j`.
    pub pairwise: Vec<Vec<usize>>,
    /// Strongest beatpath strength matrix `p[i][j]`.
    pub beatpaths: Vec<Vec<usize>>,
    /// Candidates sorted from strongest to weakest (`ranking[0]` is the Schulze winner).
    pub ranking: Vec<usize>,
    /// Schulze winning candidate index.
    pub winner: usize,
}

fn validate_ballots(ballots: &[Vec<usize>], n_candidates: usize) -> Result<(), SocialChoiceError> {
    if ballots.is_empty() || n_candidates == 0 {
        return Err(SocialChoiceError::EmptyProfile {
            reason: "ballots and candidate count must be non-empty",
        });
    }
    for ballot in ballots {
        let mut seen = vec![false; n_candidates];
        for &cand in ballot {
            if cand >= n_candidates || seen[cand] {
                return Err(SocialChoiceError::InvalidProfile {
                    reason: "ballot contains out-of-range or duplicate candidate index",
                });
            }
            seen[cand] = true;
        }
    }
    Ok(())
}

/// Computes the `n_candidates x n_candidates` Condorcet pairwise preference matrix where
/// `d[i][j]` is the number of voters strictly ranking `i` ahead of `j`.
pub fn condorcet_matrix(
    ballots: &[Vec<usize>],
    n_candidates: usize,
) -> Result<Vec<Vec<usize>>, SocialChoiceError> {
    validate_ballots(ballots, n_candidates)?;
    let mut d = vec![vec![0_usize; n_candidates]; n_candidates];
    for ballot in ballots {
        let mut rank = vec![n_candidates; n_candidates];
        for (pos, &cand) in ballot.iter().enumerate() {
            rank[cand] = pos;
        }
        for i in 0..n_candidates {
            for j in 0..n_candidates {
                if i != j && rank[i] < rank[j] {
                    d[i][j] += 1;
                }
            }
        }
    }
    Ok(d)
}

/// Returns the Condorcet winner (candidate beating every other candidate head-to-head), if one exists.
pub fn condorcet_winner(
    ballots: &[Vec<usize>],
    n_candidates: usize,
) -> Result<Option<usize>, SocialChoiceError> {
    let d = condorcet_matrix(ballots, n_candidates)?;
    for (i, row) in d.iter().enumerate() {
        if (0..n_candidates).all(|j| i == j || row[j] > d[j][i]) {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

/// Computes the Schulze beatpath ranking via Floyd-Warshall widest-path closure.
pub fn schulze_method(
    ballots: &[Vec<usize>],
    n_candidates: usize,
) -> Result<SchulzeResult, SocialChoiceError> {
    let d = condorcet_matrix(ballots, n_candidates)?;
    let mut p = vec![vec![0_usize; n_candidates]; n_candidates];
    for i in 0..n_candidates {
        for j in 0..n_candidates {
            if i != j && d[i][j] > d[j][i] {
                p[i][j] = d[i][j];
            }
        }
    }
    for k in 0..n_candidates {
        for i in 0..n_candidates {
            if i == k {
                continue;
            }
            for j in 0..n_candidates {
                if j != i && j != k {
                    p[i][j] = p[i][j].max(p[i][k].min(p[k][j]));
                }
            }
        }
    }
    let mut wins = vec![0_usize; n_candidates];
    for (i, win_slot) in wins.iter_mut().enumerate() {
        for (j, p_row) in p.iter().enumerate() {
            if i != j && p[i][j] > p_row[i] {
                *win_slot += 1;
            }
        }
    }
    let mut ranking: Vec<usize> = (0..n_candidates).collect();
    ranking.sort_by(|&a, &b| wins[b].cmp(&wins[a]).then_with(|| a.cmp(&b)));
    let winner = ranking[0];
    Ok(SchulzeResult {
        pairwise: d,
        beatpaths: p,
        ranking,
        winner,
    })
}

/// Computes the Borda count where a candidate ranked at position `pos` receives `n_candidates - 1 - pos` points.
pub fn borda_count(
    ballots: &[Vec<usize>],
    n_candidates: usize,
) -> Result<BordaResult, SocialChoiceError> {
    validate_ballots(ballots, n_candidates)?;
    let mut scores = vec![0_usize; n_candidates];
    for ballot in ballots {
        for (pos, &cand) in ballot.iter().enumerate() {
            scores[cand] += n_candidates - 1 - pos;
        }
    }
    let mut winner = 0;
    for c in 1..n_candidates {
        if scores[c] > scores[winner] {
            winner = c;
        }
    }
    Ok(BordaResult { scores, winner })
}

/// Computes Instant-Runoff Voting (`IRV`), iteratively eliminating the active candidate with
/// the fewest first-choice votes until a candidate achieves a strict majority.
pub fn instant_runoff(
    ballots: &[Vec<usize>],
    n_candidates: usize,
) -> Result<IrvResult, SocialChoiceError> {
    validate_ballots(ballots, n_candidates)?;
    let mut active = vec![true; n_candidates];
    let mut elimination_order = Vec::new();
    let mut round_tallies = Vec::new();

    loop {
        let mut tally = vec![0_usize; n_candidates];
        let mut active_votes = 0_usize;
        for ballot in ballots {
            if let Some(&choice) = ballot.iter().find(|&&c| active[c]) {
                tally[choice] += 1;
                active_votes += 1;
            }
        }
        round_tallies.push(tally.clone());
        let active_list: Vec<usize> = (0..n_candidates).filter(|&c| active[c]).collect();
        if active_list.len() == 1 {
            return Ok(IrvResult {
                winner: active_list[0],
                elimination_order,
                round_tallies,
            });
        }
        if let Some(&maj) = active_list.iter().find(|&&c| tally[c] * 2 > active_votes) {
            return Ok(IrvResult {
                winner: maj,
                elimination_order,
                round_tallies,
            });
        }
        // Eliminate active candidate with fewest first-choice votes (highest index breaks ties).
        let mut loser = active_list[0];
        for &c in &active_list[1..] {
            if tally[c] < tally[loser] || (tally[c] == tally[loser] && c > loser) {
                loser = c;
            }
        }
        active[loser] = false;
        elimination_order.push(loser);
    }
}
