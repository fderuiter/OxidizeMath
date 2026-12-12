use super::*;

impl FiniteStateGuard for RotationCurveExplorer {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn is_finite_state(&self) -> bool {
        let c = &self.cfg;
        [
            c.distance_mpc,
            c.abs_magnitude_v,
            c.gas_fraction,
            c.disk_scale_kpc,
            c.halo_log10_mass,
            c.halo_scale_kpc,
            c.halo_concentration,
            c.max_radius_kpc,
        ]
        .into_iter()
        .all(f64::is_finite)
            && c.relativity.is_valid()
            && self.samples.iter().all(|s| s.v_circ_kms.is_finite())
    }

    fn clamp_parameters(&mut self) {
        let c = &mut self.cfg;
        c.distance_mpc = clamp_finite(c.distance_mpc, 0.5, 250.0, 12.0);
        c.abs_magnitude_v = clamp_finite(c.abs_magnitude_v, -22.0, -8.0, -15.5);
        c.gas_fraction = clamp_finite(c.gas_fraction, 0.0, 0.95, 0.60);
        c.disk_scale_kpc = clamp_finite(c.disk_scale_kpc, 0.2, 5.0, 0.80);
        c.halo_log10_mass = clamp_finite(c.halo_log10_mass, 8.0, 12.0, 10.0);
        c.halo_scale_kpc = clamp_finite(c.halo_scale_kpc, 0.3, 10.0, 2.2);
        c.halo_concentration = clamp_finite(c.halo_concentration, 4.0, 25.0, 12.0);
        c.max_radius_kpc = clamp_finite(c.max_radius_kpc, 2.0, 25.0, 12.0);
        c.relativity.clamp_in_place();
        if self.is_challenge_locked() {
            Self::enforce_challenge_locks_on_state(&mut self.cfg);
        }
        self.recalculate();
    }
}
