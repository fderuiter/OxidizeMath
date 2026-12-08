// [cite:math_commons]
use super::{
    Scalar, ScalarWorkspace, SolverWorkspace, fill_standard_normal, sample_open_unit,
    sample_standard_normal, sample_standard_normal_pair,
};
use math_rng::OxidizeRng;

#[test]
#[verified_engine::verified]
fn test_scalar_f64_and_f32_identities() {
    let x64 = <f64 as Scalar>::from_f64(4.0);
    assert!((x64.sqrt() - 2.0).abs() < 1e-12);
    assert!((x64.ln().exp() - 4.0).abs() < 1e-12);
    let trig64 = <f64 as Scalar>::PI.cos();
    assert!((trig64 + 1.0).abs() < 1e-12);

    let x32 = <f32 as Scalar>::from_f64(9.0);
    assert!((x32.sqrt() - 3.0).abs() < 1e-6);
    assert!((x32.ln().exp() - 9.0).abs() < 1e-5);
    let trig32 = <f32 as Scalar>::HALF * <f32 as Scalar>::PI;
    assert!((trig32.sin() - 1.0).abs() < 1e-6);
}

#[test]
#[verified_engine::verified]
fn test_scalar_workspace_reborrow_and_partition() {
    let mut backing = [1.0_f64; 10];
    let mut ws = ScalarWorkspace::new(&mut backing);
    assert_eq!(ws.len(), 10);
    ws.zero_fill();
    assert!(ws.as_slice().iter().all(|&v| v == 0.0));

    for iter in 0..3 {
        let mut step_ws = ws.reborrow_scalars();
        let a = step_ws.take_slice(4);
        let b = step_ws.take_slice(6);
        assert_eq!(step_ws.len(), 0);
        assert!(step_ws.is_empty());
        a.fill(iter as f64 + 1.0);
        b.fill(iter as f64 + 10.0);
        assert_eq!(a[3] + b[5], 2.0 * (iter as f64) + 11.0);
    }
    assert_eq!(ws.len(), 10);

    {
        let mut byte_sub = SolverWorkspace::reborrow(&mut ws);
        let ints = byte_sub.alloc_slice::<usize>(4).expect("usize scratch");
        ints[3] = 42;
        assert_eq!(ints[3], 42);
    }
    assert_eq!(ws.len(), 10);
    assert_eq!(ws.byte_capacity(), 80);
    {
        let carved = ws.alloc_slice::<f64>(6).expect("carve 6 f64");
        assert_eq!(carved.len(), 6);
    }
    assert_eq!(ws.remaining_bytes(), 32);
    assert_eq!(ws.byte_capacity(), 80);
    assert_eq!(ws.len(), 4);
    ws.reset();
    assert_eq!(ws.remaining_bytes(), 80);
    assert_eq!(ws.byte_capacity(), 80);
    assert_eq!(ws.len(), 10);
    assert_eq!(ws.alloc_slice::<f64>(10).expect("full 10 f64").len(), 10);
}

struct FixedWordRng(u64);

impl rand_core::RngCore for FixedWordRng {
    #[verified_engine::verified]
    fn next_u32(&mut self) -> u32 {
        let v = self.0 as u32;
        debug_assert_eq!(v as u64, self.0 & 0xffff_ffff);
        v
    }

    #[verified_engine::verified]
    fn next_u64(&mut self) -> u64 {
        let v = self.0;
        debug_assert_eq!(v, self.0);
        v
    }

    #[verified_engine::verified]
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        dest.fill(0);
        debug_assert!(dest.first().is_none_or(|&b| b == 0));
    }

    #[verified_engine::verified]
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand_core::Error> {
        self.fill_bytes(dest);
        debug_assert!(dest.first().is_none_or(|&b| b == 0));
        Ok(())
    }
}

#[test]
#[verified_engine::verified]
fn test_box_muller_moments_and_open_unit_bounds() {
    let mut rng = OxidizeRng::new(0xDEC0_DED0_1234_5678);
    for _ in 0..256 {
        let u: f64 = sample_open_unit(&mut rng);
        assert!(u > 0.0 && u < 1.0);
        let u32_draw: f32 = sample_open_unit(&mut rng);
        assert!(u32_draw > 0.0_f32 && u32_draw < 1.0_f32);
    }

    let min_f32: f32 = sample_open_unit(&mut FixedWordRng(0));
    let max_f32: f32 = sample_open_unit(&mut FixedWordRng(u64::MAX));
    assert_eq!(min_f32.to_bits(), 0x3300_0000);
    assert_eq!(max_f32.to_bits(), 0x3f7f_ffff);
    assert!(min_f32 > 0.0_f32 && max_f32 < 1.0_f32);

    let mut samples = [0.0_f64; 4095];
    fill_standard_normal(&mut samples, &mut rng);
    let n = samples.len() as f64;
    let mean = samples.iter().copied().sum::<f64>() / n;
    let var = samples
        .iter()
        .map(|&z| (z - mean) * (z - mean))
        .sum::<f64>()
        / n;
    assert!(mean.abs() < 0.06, "unexpected Box-Muller mean {mean}");
    assert!(
        (var - 1.0).abs() < 0.08,
        "unexpected Box-Muller variance {var}"
    );

    let (p0, p1): (f32, f32) = sample_standard_normal_pair(&mut rng);
    let s0: f32 = sample_standard_normal(&mut rng);
    assert!(p0.is_finite() && p1.is_finite() && s0.is_finite());
}

#[test]
#[verified_engine::verified]
fn test_math_scalars_workspace_zero_copy_roundtrip() {
    use super::{Dimension, GridIndex, StepSize};

    let h = StepSize(0.25);
    let h_ms: math_scalars::StepSize = h.into();
    assert_eq!(*h_ms, 0.25);
    assert_eq!(StepSize::from(h_ms), h);

    let idx = GridIndex(7);
    let idx_ms: math_scalars::GridIndex = idx.into();
    assert_eq!(GridIndex::from(idx_ms), idx);

    let dim = Dimension(16);
    let dim_ms: math_scalars::Dimension = dim.into();
    assert_eq!(Dimension::from(dim_ms), dim);

    let mut backing = [1.0_f64, 2.0, 3.0, 4.0];
    let ptr = backing.as_ptr();
    let mut ws = ScalarWorkspace::new(&mut backing);
    {
        let mut ms_ws = ws.as_math_scalars();
        assert_eq!(ms_ws.as_slice().as_ptr(), ptr);
        let head = ms_ws.take_slice(2);
        head[0] = 99.0;
    }
    let ms_owned: math_scalars::ScalarWorkspace<'_, f64> = ws.into();
    assert_eq!(ms_owned.as_slice().as_ptr(), ptr);
    let ws_back: ScalarWorkspace<'_, f64> = ms_owned.into();
    assert_eq!(ws_back.as_slice().as_ptr(), ptr);
    assert_eq!(ws_back.as_slice()[0], 99.0);
}
