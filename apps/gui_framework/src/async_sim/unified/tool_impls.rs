use super::*;

impl<M: UnifiedModel> crate::framework::ToolSonifier for UnifiedSimTool<M> {
    fn sonification_frame(&self) -> Option<crate::audio::SonificationFrame> {
        self.current_sonification_frame()
    }

    fn acoustic_settings(&self) -> crate::audio::AcousticSettings {
        self.audio_settings
    }

    fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        self.audio_settings = settings.sanitized();
    }

    fn sample_sonification_frames(
        &mut self,
        num_frames: usize,
    ) -> Vec<crate::audio::SonificationFrame> {
        self.sample_model_sonification_frames(num_frames)
    }
}

impl<M: UnifiedModel> crate::framework::ToolStepping for UnifiedSimTool<M> {
    fn step_simulation(&mut self) {
        self.step_unified_model();
    }

    fn set_suspended(&mut self, suspended: bool) {
        self.controller.set_suspended(suspended);
        if let Some(atlas) = &mut self.atlas {
            atlas.set_suspended(suspended);
        }
    }
}
