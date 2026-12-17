//! CODATA SI energy ([`math_commons::units::ElectronVolts`]) and temperature ([`math_commons::units::Kelvin`]) unit bridges re-exported from [`math_commons`].

pub use math_commons::constants::ELEMENTARY_CHARGE_C;
pub use math_commons::units::{ElectronVolts, Kelvin};

// [cite:mmwave_radiotherapy_setup]

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_codata_ev_joule_and_kelvin_thermal_bridges() {
        let one_ev = ElectronVolts::new(1.0);
        assert!((one_ev.to_joules() - ELEMENTARY_CHARGE_C).abs() < 1e-34);
        let roundtrip = ElectronVolts::from_joules(one_ev.to_joules());
        assert!((roundtrip.as_f64() - 1.0).abs() < 1e-15);

        let room_t = Kelvin::new(300.0);
        let kt_ev = room_t.thermal_energy_ev();
        // CODATA: k_B * 300 K / e = 0.02585199978643553... eV
        assert!((kt_ev.as_f64() - 0.025_851_999_8).abs() < 1e-9);
        let recovered_t = Kelvin::from_thermal_energy_ev(kt_ev);
        assert!((recovered_t.as_f64() - 300.0).abs() < 1e-12);
    }
}
