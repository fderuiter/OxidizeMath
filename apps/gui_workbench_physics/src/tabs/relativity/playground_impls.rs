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
