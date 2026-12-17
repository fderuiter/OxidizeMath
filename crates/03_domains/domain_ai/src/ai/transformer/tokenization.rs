use engine_linalg::DenseMatrix as DMatrix;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// A basic tokenizer interface.
pub trait Tokenizer {
    /// Tokenizes the input text into a list of string tokens.
    #[verified_engine::verified]
    fn tokenize(&self, text: &str) -> Vec<String>;
}

/// A basic whitespace and punctuation tokenizer.
pub struct WordTokenizer;

impl Tokenizer for WordTokenizer {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current_token = String::new();

        for c in text.chars() {
            if c.is_alphanumeric() {
                current_token.push(c);
            } else {
                if !current_token.is_empty() {
                    tokens.push(current_token.clone());
                    current_token.clear();
                }
                if !c.is_whitespace() {
                    tokens.push(c.to_string());
                }
            }
        }
        if !current_token.is_empty() {
            tokens.push(current_token);
        }

        tokens
    }
}

/// A naive character-level tokenizer.
pub struct CharTokenizer;

impl Tokenizer for CharTokenizer {
    #[verified_engine::verified(alloc_ok = "formatter")]
    fn tokenize(&self, text: &str) -> Vec<String> {
        text.chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| c.to_string())
            .collect()
    }
}

/// Minimal Byte-Pair Encoding (`BPE`) subword tokenizer (Sennrich et al., 2016).
///
/// Splits whitespace-delimited words into character symbols and iteratively applies
/// ordered merge rules `(left, right) -> left + right`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BpeTokenizer {
    merges: Vec<(String, String)>,
}

fn split_word_chars(word: &str) -> Vec<String> {
    word.chars().map(|c| c.to_string()).collect()
}

fn apply_merge_rule(symbols: &mut Vec<String>, left: &str, right: &str) {
    if symbols.len() < 2 {
        return;
    }
    let mut merged = Vec::with_capacity(symbols.len());
    let mut i = 0;
    while i < symbols.len() {
        if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
            let mut combined = String::with_capacity(left.len() + right.len());
            combined.push_str(left);
            combined.push_str(right);
            merged.push(combined);
            i += 2;
        } else {
            merged.push(symbols[i].clone());
            i += 1;
        }
    }
    *symbols = merged;
}

impl BpeTokenizer {
    /// Constructs a `BpeTokenizer` from an explicit ordered list of merge rules.
    #[must_use]
    #[verified_engine::verified]
    pub fn from_merges(merges: Vec<(String, String)>) -> Self {
        Self { merges }
    }

    /// Returns the ordered BPE merge rules.
    #[must_use]
    #[verified_engine::verified]
    pub fn merges(&self) -> &[(String, String)] {
        &self.merges
    }

    /// Trains up to `num_merges` deterministic BPE merge rules from `corpus`.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn train(corpus: &str, num_merges: usize) -> Self {
        let mut words: Vec<Vec<String>> = WordTokenizer
            .tokenize(corpus)
            .into_iter()
            .map(|w| split_word_chars(&w))
            .collect();
        let mut merges = Vec::with_capacity(num_merges);

        for _ in 0..num_merges {
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for word in &words {
                for pair in word.windows(2) {
                    *counts
                        .entry((pair[0].clone(), pair[1].clone()))
                        .or_insert(0) += 1;
                }
            }
            let Some((best_pair, best_count)) = counts
                .into_iter()
                .max_by(|(p_a, c_a), (p_b, c_b)| c_a.cmp(c_b).then_with(|| p_b.cmp(p_a)))
            else {
                break;
            };
            if best_count < 2 {
                break;
            }
            for word in &mut words {
                apply_merge_rule(word, &best_pair.0, &best_pair.1);
            }
            merges.push(best_pair);
        }

        Self { merges }
    }

    /// Encodes a single word token into BPE subword pieces.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn tokenize_word(&self, word: &str) -> Vec<String> {
        let mut symbols = split_word_chars(word);
        for (left, right) in &self.merges {
            apply_merge_rule(&mut symbols, left, right);
        }
        symbols
    }
}

impl Default for BpeTokenizer {
    #[verified_engine::verified(alloc_ok = "constructor")]
    fn default() -> Self {
        const DEFAULT_MERGES: &[(&str, &str)] = &[
            ("t", "h"),
            ("i", "n"),
            ("e", "r"),
            ("a", "n"),
            ("t", "i"),
            ("o", "n"),
            ("t", "e"),
            ("e", "n"),
            ("a", "t"),
            ("e", "s"),
            ("r", "e"),
            ("a", "l"),
            ("o", "r"),
            ("i", "s"),
            ("o", "u"),
            ("n", "e"),
            ("e", "d"),
            ("ti", "on"),
            ("in", "g"),
            ("th", "e"),
            ("at", "te"),
            ("en", "tion"),
            ("ch", "an"),
            ("an", "is"),
        ];
        Self {
            merges: DEFAULT_MERGES
                .iter()
                .map(|&(l, r)| (l.to_string(), r.to_string()))
                .collect(),
        }
    }
}

impl Tokenizer for BpeTokenizer {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        for word in WordTokenizer.tokenize(text) {
            tokens.extend(self.tokenize_word(&word));
        }
        tokens
    }
}

/// An Embedding Matrix generator for visualization purposes.
/// In a real system, this would be a learnable parameter matrix `[vocab_size, d_model]`.
/// Here, we use a deterministic hash to generate a pseudo-embedding for any token.
pub struct PseudoEmbedding {
    /// Target token embedding vector dimension $d_{\mathrm{model}}$.
    pub d_model: usize,
}

impl PseudoEmbedding {
    /// Generates a pseudo-embedding vector for a single token.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn embed_token(&self, token: &str) -> Vec<f64> {
        let mut hasher = DefaultHasher::new();
        token.hash(&mut hasher);
        let base_hash = hasher.finish();

        let mut embedding = Vec::with_capacity(self.d_model);
        for i in 0..self.d_model {
            // Mix the hash with the dimension index to get pseudo-random but deterministic values
            let val = ((base_hash.wrapping_add(i as u64)) % 2000) as f64 / 1000.0 - 1.0;
            embedding.push(val);
        }
        embedding
    }

    /// Embeds a sequence of tokens into a `DMatrix<f64>` of shape `(seq_len, d_model)`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn embed_sequence(&self, tokens: &[String]) -> DMatrix<f64> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            return DMatrix::zeros(0, self.d_model);
        }

        let mut matrix = DMatrix::zeros(seq_len, self.d_model);
        for (i, token) in tokens.iter().enumerate() {
            let emb = self.embed_token(token);
            for j in 0..self.d_model {
                matrix[(i, j)] = emb[j];
            }
        }
        matrix
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_bpe_tokenizer_trains_and_merges_frequent_subwords() {
        let corpus = "low low low lower lower newest newest widest";
        let bpe = BpeTokenizer::train(corpus, 8);
        assert!(!bpe.merges().is_empty());

        let toks = bpe.tokenize("lower newest");
        let char_toks = CharTokenizer.tokenize("lower newest");
        assert!(toks.len() < char_toks.len());
        assert_eq!(toks.concat(), "lowernewest");
    }

    #[test]
    #[verified_engine::verified]
    fn test_bpe_default_subword_segmentation() {
        let bpe = BpeTokenizer::default();
        let toks = bpe.tokenize("Attention is all you need.");
        assert!(toks.iter().any(|t| t.len() > 1));
        assert!(toks.contains(&"tion".to_string()) || toks.contains(&"ention".to_string()));
        assert_eq!(toks.concat(), "Attentionisallyouneed.");
    }
}
