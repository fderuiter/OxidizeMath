use super::*;

impl crate::framework::ToolExporter for GeodesicPlaygroundTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot().with_audio().with_shader()
    }

    fn export_raster_image(&self) -> Option<egui::ColorImage> {
        Some(self.build_lensing_color_image())
    }

    fn export_shader_source(&self, format: ShaderExportFormat) -> Result<String, crate::GuiError> {
        match format {
            ShaderExportFormat::Wgsl => {
                (lensing_shader::build_lensing_wgsl_shader(self)).map_err(crate::GuiError::from)
            }
            ShaderExportFormat::Glsl => {
                (lensing_shader::build_lensing_glsl_shader(self, ShaderDialect::WebGl2Es300))
                    .map_err(crate::GuiError::from)
            }
        }
    }

    fn export_glsl_shader(&self, dialect: ShaderDialect) -> Result<String, crate::GuiError> {
        (lensing_shader::build_lensing_glsl_shader(self, dialect)).map_err(crate::GuiError::from)
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        self.collect_export_datasets()
    }
}

impl crate::framework::ToolStepping for GeodesicPlaygroundTool {
    fn set_suspended(&mut self, suspended: bool) {
        self.atlas.set_suspended(suspended);
    }

    fn step_simulation(&mut self) {
        self.advance_steps(self.state.steps_per_frame.clamp(1, 32));
    }
}

impl crate::framework::ToolSonifier for GeodesicPlaygroundTool {
    fn sonification_frame(&self) -> Option<crate::audio::SonificationFrame> {
        Some(if self.has_finite_parameters() {
            self.build_audio_frame()
        } else {
            crate::audio::SonificationFrame::silent()
        })
    }
    fn acoustic_settings(&self) -> crate::audio::AcousticSettings {
        self.state.audio
    }
    fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        self.state.audio = settings.sanitized();
        self.revision = self.revision.wrapping_add(1);
    }
    fn sample_sonification_frames(
        &mut self,
        num_frames: usize,
    ) -> Vec<crate::audio::SonificationFrame> {
        sim_integrators::sample_geodesic_wav_frames(self, num_frames)
    }
}
