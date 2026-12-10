use super::*;

impl crate::framework::ToolCapabilitiesMut for MriKSpaceTool {
    fn input_mut(&mut self) -> Option<&mut dyn crate::framework::ToolInputTarget> {
        Some(self)
    }
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}
