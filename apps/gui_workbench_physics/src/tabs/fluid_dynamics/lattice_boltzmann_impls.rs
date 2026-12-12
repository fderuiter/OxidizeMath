use super::*;

impl FiniteStateGuard for LbmUnified {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn is_finite_state(&self) -> bool {
        if self.diverged {
            return false;
        }
        let (f_drag, f_lift) = self.solver.hydrodynamic_forces();
        f_drag.is_finite() && f_lift.is_finite()
    }

    fn diagnostic_report(&self) -> Option<&DiagnosticReport> {
        self.diagnostic_report.as_ref()
    }

    fn diverged(&self) -> bool {
        self.diverged || !FiniteStateGuard::is_finite_state(self)
    }

    fn reset_parameters(&mut self) {
        self.diverged = false;
        self.diagnostic_report = None;
        self.step_count = 0;
    }
}
