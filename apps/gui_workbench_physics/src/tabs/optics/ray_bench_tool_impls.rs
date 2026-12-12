use super::*;

impl Default for CausticsRayBenchState {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        Self {
            scene: RayBenchSceneChoice::SphericalBiconvexLens,
            glass: GlassMaterial::Bk7Crown,
            polarization: PolarizationMode::Unpolarized,
            colormap: OpticsColormap::PerceptualThermal,
            secondary_plot: RaySecondaryPlot::FresnelPolarization,
            ray_count: 25,
            beam_half_width: 0.78,
            source_x: -2.1,
            source_y: 0.0,
            launch_angle_rad: 0.0,
            wavelength_nm: 550.0,
            polychromatic: false,
            element_scale: 1.25,
            prism_apex_deg: 55.0,
            interface_n2: 1.0,
            detector_x: 1.5,
            show_caustic_envelope: true,
        }
    }
}
