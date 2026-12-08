use super::*;
use approx::assert_relative_eq;

#[test]
#[verified_engine::verified]
fn test_scaled_dot_product_attention_dims() {
    let seq_len = 10;
    let d_k = 64;
    let d_v = 64;
    let q = DMatrix::zeros(seq_len, d_k);
    let k = DMatrix::zeros(seq_len, d_k);
    let v = DMatrix::zeros(seq_len, d_v);

    let (output, attn_weights) = scaled_dot_product_attention(&q, &k, &v, None);

    assert_eq!(output.nrows(), seq_len);
    assert_eq!(output.ncols(), d_v);
    assert_eq!(attn_weights.nrows(), seq_len);
    assert_eq!(attn_weights.ncols(), seq_len);
}

#[test]
#[verified_engine::verified]
fn test_multi_head_attention_dims() {
    let seq_len = 10;
    let d_model = 512;
    let h = 8;

    let q = DMatrix::zeros(seq_len, d_model);
    let k = DMatrix::zeros(seq_len, d_model);
    let v = DMatrix::zeros(seq_len, d_model);

    let mha = MultiHeadAttention::new(d_model, h);
    let output = mha.forward(&q, &k, &v, None);

    assert_eq!(output.nrows(), seq_len);
    assert_eq!(output.ncols(), d_model);
}

#[test]
#[verified_engine::verified]
fn test_multi_head_attention_xavier_init_deterministic_and_nonzero() {
    let mha1 = MultiHeadAttention::new(16, 4);
    let mha2 = MultiHeadAttention::new(16, 4);

    assert_eq!(mha1.w_q, mha2.w_q);
    assert_eq!(mha1.w_k, mha2.w_k);
    assert_eq!(mha1.w_v, mha2.w_v);
    assert_eq!(mha1.w_o, mha2.w_o);

    assert!(mha1.w_q.norm() > 0.0);
    assert!(mha1.w_k.norm() > 0.0);
    assert!(mha1.w_v.norm() > 0.0);
    assert!(mha1.w_o.norm() > 0.0);
    assert_ne!(mha1.w_q, mha1.w_k);

    let x = DMatrix::from_fn(4, 16, |r, c| ((r * 16 + c) as f64 + 1.0) * 0.05);
    let out = mha1.forward(&x, &x, &x, None);
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(out.norm() > 0.0);
}

#[test]
#[verified_engine::verified]
fn test_scaled_dot_product_attention_zero_dim() {
    let seq_len = 5;
    let d_k = 0; // Trigger potential division by zero
    let d_v = 10;

    let q = DMatrix::zeros(seq_len, d_k);
    let k = DMatrix::zeros(seq_len, d_k);
    let v = DMatrix::zeros(seq_len, d_v);

    let (_output, weights) = scaled_dot_product_attention(&q, &k, &v, None);

    // With d_k=0, scores should be 0. Softmax should be uniform (1/seq_len = 0.2).
    let expected_weight = 1.0 / (seq_len as f64);

    // Check that we don't have NaNs and weights are uniform
    assert!(!weights[(0, 0)].is_nan());
    assert_relative_eq!(
        weights[(0, 0)],
        expected_weight,
        epsilon = math_commons::registry::TOLERANCE_FAST
    );
}

#[test]
#[should_panic(expected = "d_model must be divisible by the number of heads h")]
#[verified_engine::verified]
fn test_non_divisible_d_model_panics() {
    let _ = MultiHeadAttention::new(65, 8);
}

#[test]
#[verified_engine::verified]
fn test_from_head_weights_roundtrip() {
    let d_model = 16;
    let h = 4;
    let d_k = d_model / h;

    let w_q: Vec<DMatrix<f64>> = (0..h)
        .map(|head| DMatrix::from_fn(d_model, d_k, |r, c| (head * 100 + r * 10 + c) as f64 * 0.01))
        .collect();
    let w_k: Vec<DMatrix<f64>> = (0..h)
        .map(|head| DMatrix::from_fn(d_model, d_k, |r, c| (head * 200 + r * 10 + c) as f64 * 0.01))
        .collect();
    let w_v: Vec<DMatrix<f64>> = (0..h)
        .map(|head| DMatrix::from_fn(d_model, d_k, |r, c| (head * 300 + r * 10 + c) as f64 * 0.01))
        .collect();
    let w_o = DMatrix::from_fn(d_model, d_model, |r, c| (r * 10 + c) as f64 * 0.01);

    let mha =
        MultiHeadAttention::from_head_weights(d_model, h, &w_q, &w_k, &w_v, w_o.clone()).unwrap();
    let (rec_q, rec_k, rec_v) = mha.to_head_weights();

    assert_eq!(rec_q, w_q);
    assert_eq!(rec_k, w_k);
    assert_eq!(rec_v, w_v);
    assert_eq!(mha.w_o, w_o);
}
