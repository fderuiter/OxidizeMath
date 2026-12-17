// [cite:attention_is_all_you_need_rust]
// [cite:engine_symbolic]

use super::*;
use crate::ai::transformer::{Decoder, Encoder, EncoderLayer};
use engine_linalg::DenseVector as RowDVector;
use engine_symbolic::tape_workspace_bytes;
use math_memory::OwnedByteArena;
use math_rng::RngCore as Rng;
use verified_engine::engine::VerifiedEngine;

fn random_matrix(rows: usize, cols: usize, rng: &mut impl Rng) -> DMatrix<f64> {
    DMatrix::from_fn(rows, cols, |_, _| {
        (math_rng::sample_closed_open::<f64, _>(rng) - 0.5) * 0.8
    })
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

fn causal_loss(
    m: &Transformer,
    src: &DMatrix<f64>,
    tgt: &DMatrix<f64>,
    seed: &DMatrix<f64>,
) -> f64 {
    let seq_tgt = tgt.nrows();
    let causal_mask = DMatrix::from_fn(seq_tgt, seq_tgt, |r, c| {
        if c > r { f64::NEG_INFINITY } else { 0.0 }
    });
    let enc = m.encoder.forward(src.clone(), None);
    let out = m
        .decoder
        .forward(tgt.clone(), &enc, Some(&causal_mask), None);
    out.as_slice()
        .iter()
        .zip(seed.as_slice())
        .map(|(&a, &b)| a * b)
        .sum()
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

    let h = 1e-4_f64;
    for (idx, &ad) in d_wq.iter().enumerate() {
        let orig = model.encoder.layers[0].self_attn.w_q.as_slice()[idx];
        let mut probe = |delta: f64| -> f64 {
            model.encoder.layers[0].self_attn.w_q.as_mut_slice()[idx] = orig + delta;
            causal_loss(&model, &src, &tgt, &seed)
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
            causal_loss(&model, &src, &tgt, &seed)
        };
        let fd = (probe(-2.0 * h) - 8.0 * probe(-h) + 8.0 * probe(h) - probe(2.0 * h)) / (12.0 * h);
        model.decoder.layers[0].feed_forward.w1.as_mut_slice()[idx] = orig;
        let rel = (ad - fd).abs() / fd.abs().max(1e-12);
        assert!(rel < 1e-6, "dec ffn w1[{idx}] rel_err = {rel:e}");
    }
}

struct OwnedMhaGrads {
    w_q: Vec<f64>,
    w_k: Vec<f64>,
    w_v: Vec<f64>,
    w_o: Vec<f64>,
}

impl OwnedMhaGrads {
    fn zeros(d_model: usize) -> Self {
        let n = d_model * d_model;
        Self {
            w_q: vec![0.0; n],
            w_k: vec![0.0; n],
            w_v: vec![0.0; n],
            w_o: vec![0.0; n],
        }
    }

    fn as_mut(&mut self) -> MhaGradsMut<'_> {
        MhaGradsMut {
            w_q: &mut self.w_q,
            w_k: &mut self.w_k,
            w_v: &mut self.w_v,
            w_o: &mut self.w_o,
        }
    }
}

struct OwnedFfnGrads {
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
}

impl OwnedFfnGrads {
    fn zeros(d_model: usize, d_ff: usize) -> Self {
        Self {
            w1: vec![0.0; d_model * d_ff],
            b1: vec![0.0; d_ff],
            w2: vec![0.0; d_ff * d_model],
            b2: vec![0.0; d_model],
        }
    }

    fn as_mut(&mut self) -> FfnGradsMut<'_> {
        FfnGradsMut {
            w1: &mut self.w1,
            b1: &mut self.b1,
            w2: &mut self.w2,
            b2: &mut self.b2,
        }
    }
}

#[test]
fn transformer_decoder_only_and_multi_head_tape_capacity() {
    let dec_only = Transformer {
        encoder: Encoder::new_with_layers(vec![]),
        decoder: Decoder::new_with_layers(vec![DecoderLayer::new(24, 4, 48)]),
    };
    let cap_dec = dec_only.tape_capacity(3, 3);
    let cap_1h = Transformer {
        encoder: Encoder::new_with_layers(vec![]),
        decoder: Decoder::new_with_layers(vec![DecoderLayer::new(24, 1, 48)]),
    }
    .tape_capacity(3, 3);
    assert!(cap_dec.vars > cap_1h.vars);
}

struct OwnedEncGrads {
    sa: OwnedMhaGrads,
    ffn: OwnedFfnGrads,
    n1g: Vec<f64>,
    n1b: Vec<f64>,
    n2g: Vec<f64>,
    n2b: Vec<f64>,
}

impl OwnedEncGrads {
    fn zeros(d_model: usize, d_ff: usize) -> Self {
        Self {
            sa: OwnedMhaGrads::zeros(d_model),
            ffn: OwnedFfnGrads::zeros(d_model, d_ff),
            n1g: vec![0.0; d_model],
            n1b: vec![0.0; d_model],
            n2g: vec![0.0; d_model],
            n2b: vec![0.0; d_model],
        }
    }

    fn as_mut(&mut self) -> EncoderLayerGradsMut<'_> {
        EncoderLayerGradsMut {
            self_attn: self.sa.as_mut(),
            norm1_gamma: &mut self.n1g,
            norm1_beta: &mut self.n1b,
            ffn: self.ffn.as_mut(),
            norm2_gamma: &mut self.n2g,
            norm2_beta: &mut self.n2b,
        }
    }
}

struct OwnedDecGrads {
    sa: OwnedMhaGrads,
    ca: OwnedMhaGrads,
    ffn: OwnedFfnGrads,
    n1g: Vec<f64>,
    n1b: Vec<f64>,
    n2g: Vec<f64>,
    n2b: Vec<f64>,
    n3g: Vec<f64>,
    n3b: Vec<f64>,
}

impl OwnedDecGrads {
    fn zeros(d_model: usize, d_ff: usize) -> Self {
        Self {
            sa: OwnedMhaGrads::zeros(d_model),
            ca: OwnedMhaGrads::zeros(d_model),
            ffn: OwnedFfnGrads::zeros(d_model, d_ff),
            n1g: vec![0.0; d_model],
            n1b: vec![0.0; d_model],
            n2g: vec![0.0; d_model],
            n2b: vec![0.0; d_model],
            n3g: vec![0.0; d_model],
            n3b: vec![0.0; d_model],
        }
    }

    fn as_mut(&mut self) -> DecoderLayerGradsMut<'_> {
        DecoderLayerGradsMut {
            self_attn: self.sa.as_mut(),
            norm1_gamma: &mut self.n1g,
            norm1_beta: &mut self.n1b,
            cross_attn: self.ca.as_mut(),
            norm2_gamma: &mut self.n2g,
            norm2_beta: &mut self.n2b,
            ffn: self.ffn.as_mut(),
            norm3_gamma: &mut self.n3g,
            norm3_beta: &mut self.n3b,
        }
    }
}

#[test]
fn transformer_backward_all_on_workspace_zero_alloc_and_parity() {
    let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(123);
    let (seq_src, seq_tgt, d_model, heads, d_ff) = (2, 3, 4, 2, 6);
    let mut model = build_test_transformer(d_model, heads, d_ff, &mut rng);
    let src = random_matrix(seq_src, d_model, &mut rng);
    let tgt = random_matrix(seq_tgt, d_model, &mut rng);
    let seed = random_matrix(seq_tgt, d_model, &mut rng);

    let cap = model.tape_capacity(seq_src, seq_tgt);
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let (mut d_src, mut d_tgt) = (vec![0.0; src.len()], vec![0.0; tgt.len()]);
    let mut enc_buf = OwnedEncGrads::zeros(d_model, d_ff);
    let mut dec_buf = OwnedDecGrads::zeros(d_model, d_ff);
    let mut enc_g = [enc_buf.as_mut()];
    let mut dec_g = [dec_buf.as_mut()];

    let _guard = crate::VERIFIED_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        model
            .backward_all_on_workspace(
                &src, &tgt, &seed, &mut arena, &mut d_src, &mut d_tgt, &mut enc_g, &mut dec_g,
            )
            .expect("zero-alloc backward_all_on_workspace");
    });
    assert_eq!(metrics.heap_allocations, 0);

    let h = 1e-5_f64;
    let orig = model.decoder.layers[0].cross_attn.w_v.as_slice()[0];
    let mut probe = |delta: f64| -> f64 {
        model.decoder.layers[0].cross_attn.w_v.as_mut_slice()[0] = orig + delta;
        causal_loss(&model, &src, &tgt, &seed)
    };
    let fd = (probe(h) - probe(-h)) / (2.0 * h);
    model.decoder.layers[0].cross_attn.w_v.as_mut_slice()[0] = orig;
    let rel = (dec_buf.ca.w_v[0] - fd).abs() / fd.abs().max(1e-12);
    assert!(rel < 1e-5, "dec cross_attn w_v[0] rel_err = {rel:e}");
}

#[test]
fn transformer_multi_layer_causal_backward_all_finite_diff_parity() {
    let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(777);
    let (seq_src, seq_tgt, d_model, heads, d_ff) = (2, 3, 4, 2, 6);
    let mut model = Transformer::new(2, 2, d_model, heads, d_ff);
    let src = random_matrix(seq_src, d_model, &mut rng);
    let tgt = random_matrix(seq_tgt, d_model, &mut rng);
    let seed = random_matrix(seq_tgt, d_model, &mut rng);

    let cap = model.tape_capacity(seq_src, seq_tgt);
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let (mut d_src, mut d_tgt) = (vec![0.0; src.len()], vec![0.0; tgt.len()]);
    let mut enc0 = OwnedEncGrads::zeros(d_model, d_ff);
    let mut enc1 = OwnedEncGrads::zeros(d_model, d_ff);
    let mut dec0 = OwnedDecGrads::zeros(d_model, d_ff);
    let mut dec1 = OwnedDecGrads::zeros(d_model, d_ff);
    let mut enc_g = [enc0.as_mut(), enc1.as_mut()];
    let mut dec_g = [dec0.as_mut(), dec1.as_mut()];

    model
        .backward_all_on_workspace(
            &src, &tgt, &seed, &mut arena, &mut d_src, &mut d_tgt, &mut enc_g, &mut dec_g,
        )
        .expect("2-layer backward_all_on_workspace");

    let h = 1e-5_f64;
    let orig_e1 = model.encoder.layers[1].self_attn.w_k.as_slice()[0];
    let mut probe_e1 = |delta: f64| -> f64 {
        model.encoder.layers[1].self_attn.w_k.as_mut_slice()[0] = orig_e1 + delta;
        causal_loss(&model, &src, &tgt, &seed)
    };
    let fd_e1 = (probe_e1(h) - probe_e1(-h)) / (2.0 * h);
    model.encoder.layers[1].self_attn.w_k.as_mut_slice()[0] = orig_e1;
    let rel_e1 = (enc1.sa.w_k[0] - fd_e1).abs() / fd_e1.abs().max(1e-10);
    assert!(rel_e1 < 1e-4, "enc layer 1 w_k[0] rel_err = {rel_e1:e}");

    let orig_d1 = model.decoder.layers[1].self_attn.w_o.as_slice()[0];
    let mut probe_d1 = |delta: f64| -> f64 {
        model.decoder.layers[1].self_attn.w_o.as_mut_slice()[0] = orig_d1 + delta;
        causal_loss(&model, &src, &tgt, &seed)
    };
    let fd_d1 = (probe_d1(h) - probe_d1(-h)) / (2.0 * h);
    model.decoder.layers[1].self_attn.w_o.as_mut_slice()[0] = orig_d1;
    let rel_d1 = (dec1.sa.w_o[0] - fd_d1).abs() / fd_d1.abs().max(1e-10);
    assert!(rel_d1 < 1e-4, "dec layer 1 w_o[0] rel_err = {rel_d1:e}");
}
