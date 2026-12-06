// [cite:attention_is_all_you_need_rust]
// [cite:engine_symbolic]

use super::*;
use crate::ai::transformer::{Decoder, Encoder};
use engine_symbolic::tape_workspace_bytes;
use math_memory::OwnedByteArena;
use nalgebra::RowDVector;
use rand::Rng;
use verified_engine::engine::VerifiedEngine;

fn random_matrix(rows: usize, cols: usize, rng: &mut impl Rng) -> DMatrix<f64> {
    DMatrix::from_fn(rows, cols, |_, _| (rng.r#gen::<f64>() - 0.5) * 0.8)
}

fn build_test_transformer(
    d_model: usize,
    heads: usize,
    d_ff: usize,
    rng: &mut impl Rng,
) -> Transformer {
    let mut enc_layer = EncoderLayer::new(d_model, heads, d_ff);
    enc_layer.self_attn.w_q = random_matrix(d_model, d_model, rng);
    enc_layer.self_attn.w_k = random_matrix(d_model, d_model, rng);
    enc_layer.self_attn.w_v = random_matrix(d_model, d_model, rng);
    enc_layer.self_attn.w_o = random_matrix(d_model, d_model, rng);
    enc_layer.feed_forward.w1 = random_matrix(d_model, d_ff, rng);
    enc_layer.feed_forward.b1 = RowDVector::from_element(d_ff, 0.2);
    enc_layer.feed_forward.w2 = random_matrix(d_ff, d_model, rng);
    enc_layer.feed_forward.b2 = RowDVector::from_element(d_model, -0.05);

    let mut dec_layer = DecoderLayer::new(d_model, heads, d_ff);
    dec_layer.self_attn.w_q = random_matrix(d_model, d_model, rng);
    dec_layer.self_attn.w_k = random_matrix(d_model, d_model, rng);
    dec_layer.self_attn.w_v = random_matrix(d_model, d_model, rng);
    dec_layer.self_attn.w_o = random_matrix(d_model, d_model, rng);
    dec_layer.cross_attn.w_q = random_matrix(d_model, d_model, rng);
    dec_layer.cross_attn.w_k = random_matrix(d_model, d_model, rng);
    dec_layer.cross_attn.w_v = random_matrix(d_model, d_model, rng);
    dec_layer.cross_attn.w_o = random_matrix(d_model, d_model, rng);
    dec_layer.feed_forward.w1 = random_matrix(d_model, d_ff, rng);
    dec_layer.feed_forward.b1 = RowDVector::from_element(d_ff, 0.25);
    dec_layer.feed_forward.w2 = random_matrix(d_ff, d_model, rng);

    Transformer {
        encoder: Encoder::new_with_layers(vec![enc_layer]),
        decoder: Decoder::new_with_layers(vec![dec_layer]),
    }
}

#[test]
fn transformer_reverse_tape_gradient_parity_and_zero_alloc() {
    let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(99);
    let (seq_src, seq_tgt, d_model, heads, d_ff) = (2, 2, 4, 2, 6);
    let mut model = build_test_transformer(d_model, heads, d_ff, &mut rng);
    let src = DMatrix::from_row_slice(
        seq_src,
        d_model,
        &[0.2, 0.7, -0.4, 1.1, -0.5, 0.3, 0.9, -0.2],
    );
    let tgt = DMatrix::from_row_slice(
        seq_tgt,
        d_model,
        &[-0.3, 0.8, 0.1, -0.6, 0.6, -0.1, 0.4, 0.9],
    );
    let seed = random_matrix(seq_tgt, d_model, &mut rng);

    let cap = model.tape_capacity(seq_src, seq_tgt);
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let (mut d_src, mut d_tgt) = (vec![0.0; src.len()], vec![0.0; tgt.len()]);
    let (mut d_wq, mut d_w1) = (vec![0.0; d_model * d_model], vec![0.0; d_model * d_ff]);

    let _guard = crate::VERIFIED_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        model
            .backward_on_workspace(
                &src, &tgt, &seed, &mut arena, &mut d_src, &mut d_tgt, &mut d_wq, &mut d_w1,
            )
            .expect("zero-alloc transformer backward");
    });
    assert_eq!(metrics.heap_allocations, 0);

    let eval_loss = |m: &Transformer| -> f64 {
        let enc = m.encoder.forward(src.clone(), None);
        m.decoder.forward(tgt.clone(), &enc, None, None).dot(&seed)
    };
    let h = 1e-4_f64;
    for (idx, &ad) in d_wq.iter().enumerate() {
        let orig = model.encoder.layers[0].self_attn.w_q.as_slice()[idx];
        let mut probe = |delta: f64| -> f64 {
            model.encoder.layers[0].self_attn.w_q.as_mut_slice()[idx] = orig + delta;
            eval_loss(&model)
        };
        let fd = (probe(-2.0 * h) - 8.0 * probe(-h) + 8.0 * probe(h) - probe(2.0 * h)) / (12.0 * h);
        model.encoder.layers[0].self_attn.w_q.as_mut_slice()[idx] = orig;
        let rel = (ad - fd).abs() / fd.abs().max(1e-12);
        assert!(rel < 1e-6, "enc w_q[{idx}] rel_err = {rel:e}");
    }
    for (idx, &ad) in d_w1.iter().enumerate() {
        let orig = model.decoder.layers[0].feed_forward.w1.as_slice()[idx];
        let mut probe = |delta: f64| -> f64 {
            model.decoder.layers[0].feed_forward.w1.as_mut_slice()[idx] = orig + delta;
            eval_loss(&model)
        };
        let fd = (probe(-2.0 * h) - 8.0 * probe(-h) + 8.0 * probe(h) - probe(2.0 * h)) / (12.0 * h);
        model.decoder.layers[0].feed_forward.w1.as_mut_slice()[idx] = orig;
        let rel = (ad - fd).abs() / fd.abs().max(1e-12);
        assert!(rel < 1e-6, "dec ffn w1[{idx}] rel_err = {rel:e}");
    }
}
