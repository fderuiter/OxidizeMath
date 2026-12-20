use super::{
    ArrayState, Euler, Heun, OdeModel, OdeSystem, RungeKutta4, SliceOdeSystem, Solver,
    SplitTimeStepper, TiledRungeKutta4, TimeStepper, VecState, VectorOperations, rk4_step_copy,
};
use std::cell::Cell;
use std::ops::{Add, AddAssign, Mul, MulAssign};
use verified_engine::engine::VerifiedEngine;

#[derive(Clone, Debug)]
struct CountingVecState {
    inner: VecState,
    passes: std::rc::Rc<Cell<usize>>,
}

impl CountingVecState {
    fn new(values: Vec<f64>, passes: std::rc::Rc<Cell<usize>>) -> Self {
        Self {
            inner: VecState(values),
            passes,
        }
    }
}

impl Add for CountingVecState {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            inner: self.inner + rhs.inner,
            passes: self.passes,
        }
    }
}

impl AddAssign for CountingVecState {
    fn add_assign(&mut self, rhs: Self) {
        self.inner += rhs.inner;
    }
}

impl Mul<f64> for CountingVecState {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            inner: self.inner * rhs,
            passes: self.passes,
        }
    }
}

impl MulAssign<f64> for CountingVecState {
    fn mul_assign(&mut self, rhs: f64) {
        self.inner *= rhs;
    }
}

impl VectorOperations for CountingVecState {
    fn scale_add(&mut self, other: &Self, scale: f64) {
        self.passes.set(self.passes.get() + 1);
        self.inner.scale_add(&other.inner, scale);
    }

    fn copy_from(&mut self, other: &Self) {
        self.passes.set(self.passes.get() + 1);
        self.inner.copy_from(&other.inner);
    }

    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        self.passes.set(self.passes.get() + 1);
        self.inner
            .copy_from_scaled(&source.inner, &other.inner, scale);
    }

    fn rk4_stage1_init(
        &mut self,
        y_n: &Self,
        k: &Self,
        acc_scale: f64,
        stage_out: &mut Self,
        stage_scale: f64,
    ) {
        self.passes.set(self.passes.get() + 1);
        self.inner.rk4_stage1_init(
            &y_n.inner,
            &k.inner,
            acc_scale,
            &mut stage_out.inner,
            stage_scale,
        );
    }

    fn rk4_stage_accum_prepare(
        &mut self,
        y_n: &Self,
        k: &Self,
        acc_scale: f64,
        stage_out: &mut Self,
        stage_scale: f64,
    ) {
        self.passes.set(self.passes.get() + 1);
        self.inner.rk4_stage_accum_prepare(
            &y_n.inner,
            &k.inner,
            acc_scale,
            &mut stage_out.inner,
            stage_scale,
        );
    }
}

struct CountingDecay {
    passes: std::rc::Rc<Cell<usize>>,
}

impl OdeSystem<CountingVecState> for CountingDecay {
    fn derivative(&self, _t: f64, state: &CountingVecState) -> CountingVecState {
        let mut out = state.clone();
        self.derivative_in_place(0.0, state, &mut out);
        out
    }

    fn derivative_in_place(&self, _t: f64, state: &CountingVecState, out: &mut CountingVecState) {
        self.passes.set(self.passes.get() + 1);
        for (o, &i) in out.inner.0.iter_mut().zip(state.inner.0.iter()) {
            *o = -i;
        }
    }
}

struct NonAutonomousDecay;

impl OdeSystem<VecState> for NonAutonomousDecay {
    fn derivative(&self, t: f64, state: &VecState) -> VecState {
        let mut out = state.clone();
        self.derivative_in_place(t, state, &mut out);
        out
    }

    fn derivative_in_place(&self, t: f64, state: &VecState, out: &mut VecState) {
        for (idx, (o, &y)) in out.0.iter_mut().zip(state.0.iter()).enumerate() {
            let rate = 1.0 + 0.001 * (idx as f64);
            *o = -rate * y + 0.1 * t.cos();
        }
    }
}

impl SliceOdeSystem for NonAutonomousDecay {
    fn derivative_slice(&self, t: f64, offset: usize, state: &[f64], out: &mut [f64]) {
        let forcing = 0.1 * t.cos();
        for (local_idx, (o, &y)) in out.iter_mut().zip(state.iter()).enumerate() {
            let rate = 1.0 + 0.001 * ((offset + local_idx) as f64);
            *o = -rate * y + forcing;
        }
    }
}

#[test]
fn test_rk4_step_and_step_from_execute_8_passes_and_heun_executes_4() {
    let passes = std::rc::Rc::new(Cell::new(0));
    let mut state = CountingVecState::new(vec![1.0; 16], passes.clone());
    let mut next_state = CountingVecState::new(vec![0.0; 16], passes.clone());
    let sys = CountingDecay {
        passes: passes.clone(),
    };

    let mut rk4 = RungeKutta4::new(&state);
    passes.set(0);
    rk4.step(&sys, 0.0, &mut state, 0.01);
    assert_eq!(passes.get(), 8, "RungeKutta4::step must execute 8 passes");

    passes.set(0);
    rk4.step_from(&sys, 0.0, &state, &mut next_state, 0.01);
    assert_eq!(
        passes.get(),
        8,
        "RungeKutta4::step_from must execute 8 passes"
    );

    let mut heun = Heun::new(&state);
    passes.set(0);
    heun.step(&sys, 0.0, &mut state, 0.01);
    assert_eq!(passes.get(), 4, "Heun::step must execute 4 fused passes");
}

#[test]
fn test_tiled_rk4_matches_fused_rk4_within_1e_14_and_zero_alloc() {
    for &len in &[0usize, 7, 255, 256, 257, 512, 513, 1024, 2053] {
        let init: Vec<f64> = (0..len).map(|i| 1.0 + 0.01 * (i as f64)).collect();
        let mut ref_state = VecState(init.clone());
        let mut tiled_state = init;
        let mut rk4 = RungeKutta4::new(&ref_state);
        let tiled = TiledRungeKutta4::new();
        let dt = 0.01;

        VerifiedEngine::run_verified(|| {
            for step_idx in 0..5 {
                let t = (step_idx as f64) * dt;
                rk4.step(&NonAutonomousDecay, t, &mut ref_state, dt);
                tiled.step_slice(&NonAutonomousDecay, t, &mut tiled_state, dt);
            }
        });

        for (&a, &b) in ref_state.0.iter().zip(tiled_state.iter()) {
            assert!(
                (a - b).abs() <= 1e-14,
                "Tiled vs fused RK4 drift exceeded 1e-14 for len={}: {} vs {}",
                len,
                a,
                b
            );
        }
    }
}

#[test]
fn test_tiled_rk4_passes_exact_tile_and_tail_offsets() {
    assert_eq!(TiledRungeKutta4::TILE, 256);

    struct OffsetRecorder {
        calls: std::cell::RefCell<Vec<(usize, usize)>>,
    }

    impl SliceOdeSystem for OffsetRecorder {
        fn derivative_slice(&self, _t: f64, offset: usize, state: &[f64], out: &mut [f64]) {
            self.calls.borrow_mut().push((offset, state.len()));
            for (o, &y) in out.iter_mut().zip(state.iter()) {
                *o = -y;
            }
        }
    }

    let solver = TiledRungeKutta4::new();
    let cases: &[(usize, &[(usize, usize)])] = &[
        (0, &[]),
        (7, &[(0, 7)]),
        (255, &[(0, 255)]),
        (256, &[(0, 256)]),
        (257, &[(0, 256), (256, 1)]),
        (512, &[(0, 256), (256, 256)]),
        (513, &[(0, 256), (256, 256), (512, 1)]),
    ];

    for &(len, expected_tiles) in cases {
        let recorder = OffsetRecorder {
            calls: std::cell::RefCell::new(Vec::new()),
        };
        let mut state = vec![1.0_f64; len];
        solver.step_slice(&recorder, 0.0, &mut state, 0.01);

        let expected: Vec<(usize, usize)> = expected_tiles
            .iter()
            .flat_map(|&pair| std::iter::repeat_n(pair, 4))
            .collect();
        assert_eq!(
            *recorder.calls.borrow(),
            expected,
            "Unexpected (offset, len) sequence for len={len}"
        );
    }
}

#[test]
fn test_ode_model_step_with_and_split_timestepper_zero_alloc_on_vec_state() {
    let init = VecState(vec![1.0; 128]);
    let mut model = OdeModel::new(init.clone(), NonAutonomousDecay, RungeKutta4::new(&init));
    let mut alt_rk4 = RungeKutta4::new(&init);
    let mut alt_euler = Euler::new(&init);

    VerifiedEngine::run_verified(|| {
        for _ in 0..4 {
            model.step_with(&mut alt_rk4, 0.01);
            model.step_split_with(&mut alt_euler, 0.01);
        }
    });

    assert!((model.time() - 0.08).abs() < 1e-12);
    assert!(model.get_state().0.iter().all(|v| v.is_finite()));
}

#[test]
fn test_rk4_step_copy_and_try_step_with_failure_preserves_state() {
    struct Harmonic;
    impl OdeSystem<ArrayState<2>> for Harmonic {
        fn derivative(&self, _t: f64, s: &ArrayState<2>) -> ArrayState<2> {
            ArrayState([s.0[1], -s.0[0]])
        }
        fn derivative_in_place(&self, _t: f64, s: &ArrayState<2>, out: &mut ArrayState<2>) {
            out.0[0] = s.0[1];
            out.0[1] = -s.0[0];
        }
    }

    let mut copy_state = ArrayState([1.0, 0.0]);
    let mut rk4_state = copy_state;
    let mut rk4 = RungeKutta4::new(&rk4_state);

    VerifiedEngine::run_verified(|| {
        for _ in 0..10 {
            rk4_step_copy(&Harmonic, 0.0, &mut copy_state, 0.05);
            rk4.step(&Harmonic, 0.0, &mut rk4_state, 0.05);
        }
    });
    assert!(copy_state.max_abs_diff(&rk4_state) <= 1e-14);

    let before_fail = rk4_state;
    let mut calls = 0usize;
    let ok = rk4.try_step_with(0.0, &mut rk4_state, 0.05, |_, _, _| {
        calls += 1;
        calls < 3
    });
    assert!(!ok);
    assert_eq!(rk4_state, before_fail);
}
