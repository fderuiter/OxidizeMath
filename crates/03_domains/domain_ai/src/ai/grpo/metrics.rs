use std::collections::HashMap;

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn ngram_counts(tokens: &[&str], n: usize) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    if n == 0 || tokens.len() < n {
        return counts;
    }
    for window in tokens.windows(n) {
        *counts.entry(window.join(" ")).or_insert(0) += 1;
    }
    counts
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn clipped_ngram_precision(cand_tokens: &[&str], ref_tokens: &[&str], n: usize) -> f64 {
    let cand_counts = ngram_counts(cand_tokens, n);
    let total_cand: usize = cand_counts.values().sum();
    if total_cand == 0 {
        return 0.0;
    }
    let ref_counts = ngram_counts(ref_tokens, n);
    let clipped_matches: usize = cand_counts
        .iter()
        .map(|(gram, &c_cnt)| c_cnt.min(ref_counts.get(gram).copied().unwrap_or(0)))
        .sum();
    if n == 1 {
        clipped_matches as f64 / total_cand as f64
    } else {
        // Chen & Cherry (2014) add-1 smoothing for higher-order n-grams prevents zero collapse.
        (clipped_matches as f64 + 1.0) / (total_cand as f64 + 1.0)
    }
}

/// Computes sentence-level multiset smoothed BLEU score in `[0.0, 1.0]`.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn smoothed_bleu(candidate: &str, reference: &str) -> f64 {
    let cand_tokens: Vec<&str> = candidate.split_whitespace().collect();
    let ref_tokens: Vec<&str> = reference.split_whitespace().collect();
    let cand_len = cand_tokens.len();
    let ref_len = ref_tokens.len();
    if cand_len == 0 || ref_len == 0 {
        return 0.0;
    }

    let max_n = 4.min(cand_len).min(ref_len);
    let mut log_prec_sum = 0.0;
    for n in 1..=max_n {
        let p_n = clipped_ngram_precision(&cand_tokens, &ref_tokens, n);
        if p_n <= 0.0 {
            return 0.0;
        }
        log_prec_sum += p_n.ln();
    }

    let brevity_penalty = if cand_len >= ref_len {
        1.0
    } else {
        (1.0 - (ref_len as f64) / (cand_len as f64)).exp()
    };

    (brevity_penalty * (log_prec_sum / (max_n as f64)).exp()).clamp(0.0, 1.0)
}

/// Pairwise distance between questions using multiset smoothed BLEU score.
///
/// # Arguments
///
/// * `question_i` - The first question string.
/// * `question_j` - The second question string.
///
/// # Returns
///
/// The distance between the questions (`1.0 - smoothed_bleu`).
#[verified_engine::verified]
pub fn pairwise_distance_bleu(question_i: &str, question_j: &str) -> f64 {
    let score = smoothed_bleu(question_i, question_j);
    1.0 - score
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    #[verified_engine::verified]
    fn test_smoothed_bleu_nonzero_on_two_word_candidates_and_multiset_clipping() {
        // Exact 2-word match achieves BLEU = 1.0 (distance = 0.0), not collapsed to 0.
        assert_relative_eq!(
            smoothed_bleu("hello world", "hello world"),
            1.0,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            pairwise_distance_bleu("hello world", "hello world"),
            0.0,
            epsilon = 1e-12
        );

        // Partial 2-word match has strictly positive BLEU in (0, 1).
        let partial = smoothed_bleu("hello rust", "hello world");
        assert!(partial > 0.0 && partial < 1.0, "partial BLEU = {partial}");

        // Multiset clipping: repeating "the" 4 times vs 1 occurrence in reference yields p1 = 1/4, not 1.0.
        let rep = smoothed_bleu("the the the the", "the cat sat down");
        assert!(
            rep < 0.5,
            "repeated-token BLEU should be penalized, got {rep}"
        );
    }
}
