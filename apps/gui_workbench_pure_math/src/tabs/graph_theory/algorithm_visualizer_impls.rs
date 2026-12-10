use super::*;

impl crate::framework::ToolPersistence for AlgorithmVisualizerTool {
    fn state_revision(&self) -> u64 {
        self.revision.max(1)
    }

    fn save_state(&self) -> Option<String> {
        let on_bus = self.synced_bus_revision.is_some()
            || (self.active_shared_graph.is_some() && self.follow_workspace_graph);
        let include_sink = !on_bus
            && (self.selected_algorithm == Algorithm::MaxFlowMinCut || self.is_custom_topology);
        let custom_topology = (!on_bus && self.is_custom_topology)
            .then(|| self.export_shared_topology().to_compact_state());
        let frozen_graph = (!self.follow_workspace_graph && !self.is_custom_topology)
            .then(|| self.active_shared_graph.as_deref().cloned())
            .flatten();
        serde_json::to_string(&AlgorithmVisualizerState {
            selected_algorithm: self.selected_algorithm,
            start_node: if on_bus {
                self.local_start_node
            } else {
                self.start_node
            },
            sink_node: include_sink
                .then(|| self.effective_sink_node(self.start_node))
                .flatten(),
            playback_speed: self.playback_speed,
            follow_workspace_graph: self.follow_workspace_graph,
            frozen_graph,
            custom_topology,
            topology_source: self.topology_source,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let loaded: AlgorithmVisualizerState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid AlgorithmVisualizer state: {e}"))?;
        if !loaded.playback_speed.is_finite() || !(0.5..=5.0).contains(&loaded.playback_speed) {
            return Err(crate::GuiError::from(format!(
                "playback_speed out of [0.5, 5.0]: {}",
                loaded.playback_speed
            )));
        }
        self.apply_loaded_topology_state(&loaded)?;
        self.selected_algorithm = loaded.selected_algorithm;
        self.topology_source = loaded.topology_source;
        self.follow_workspace_graph =
            loaded.follow_workspace_graph && loaded.custom_topology.is_none();
        self.start_node = loaded.start_node;
        self.local_start_node = loaded.start_node;
        if let Some(id) = loaded.start_node {
            self.focused_node = id;
        }
        self.sink_node = loaded
            .sink_node
            .or_else(|| self.effective_sink_node(self.start_node));
        self.playback_speed = loaded.playback_speed;
        if self.follow_workspace_graph {
            self.applied_bus_revision = 0;
        }
        self.bump_revision();
        self.run_algorithm();
        Ok(())
    }
}
