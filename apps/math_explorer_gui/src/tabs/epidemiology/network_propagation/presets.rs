//! Starter and containment challenge presets for [`super::NetworkPropagationTool`].

use super::{DEFAULT_CONTAINMENT_BUDGET, DEFAULT_NETWORK_SEED};
use crate::app::bus::{SharedGraphSnapshot, TopologySource};

#[verified_engine::verified]
const fn default_seed() -> u64 {
    DEFAULT_NETWORK_SEED
}

const fn is_default_seed(seed: &u64) -> bool {
    *seed == DEFAULT_NETWORK_SEED
}

const fn default_budget() -> usize {
    DEFAULT_CONTAINMENT_BUDGET
}

const fn is_default_budget(budget: &usize) -> bool {
    *budget == DEFAULT_CONTAINMENT_BUDGET
}

const fn default_true() -> bool {
    true
}

const fn is_false(value: &bool) -> bool {
    !*value
}

const fn is_true(value: &bool) -> bool {
    *value
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NetPropState {
    pub(super) num_nodes: usize,
    pub(super) beta: f64,
    pub(super) gamma: f64,
    #[serde(default = "default_seed", skip_serializing_if = "is_default_seed")]
    pub(super) seed: u64,
    #[serde(default = "default_budget", skip_serializing_if = "is_default_budget")]
    pub(super) budget: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) vaccinated_nodes: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) quarantined_edges: Vec<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) is_running: bool,
    #[serde(default, skip_serializing_if = "TopologySource::is_default")]
    pub(super) topology_source: TopologySource,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub(super) follow_workspace_graph: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) seeded_graph: Option<SharedGraphSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) frozen_graph: Option<SharedGraphSnapshot>,
}

pub(super) const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Graph Epidemic Spread",
    "domain": "epidemiology",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "num_nodes": 60,
    "beta": 0.15,
    "gamma": 0.05
  }
}"#;

pub(super) const HUB_SPOKE_SUPERSPREADERS_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Hub-and-Spoke Superspreaders",
    "domain": "epidemiology",
    "timestamp": "2026-11-21T00:00:00Z"
  },
  "config": {
    "num_nodes": 13,
    "beta": 0.08,
    "gamma": 0.10,
    "follow_workspace_graph": true,
    "seeded_graph": {
      "revision": 1,
      "nodes": [
        { "id": 0, "norm_pos": [0.50, 0.50] },
        { "id": 1, "norm_pos": [0.88, 0.50] },
        { "id": 2, "norm_pos": [0.83, 0.69] },
        { "id": 3, "norm_pos": [0.69, 0.83] },
        { "id": 4, "norm_pos": [0.50, 0.88] },
        { "id": 5, "norm_pos": [0.31, 0.83] },
        { "id": 6, "norm_pos": [0.17, 0.69] },
        { "id": 7, "norm_pos": [0.12, 0.50] },
        { "id": 8, "norm_pos": [0.17, 0.31] },
        { "id": 9, "norm_pos": [0.31, 0.17] },
        { "id": 10, "norm_pos": [0.50, 0.12] },
        { "id": 11, "norm_pos": [0.69, 0.17] },
        { "id": 12, "norm_pos": [0.83, 0.31] }
      ],
      "edges": [
        [0, 1, 1.0],
        [0, 2, 1.0],
        [0, 3, 1.0],
        [0, 4, 1.0],
        [0, 5, 1.0],
        [0, 6, 1.0],
        [0, 7, 1.0],
        [0, 8, 1.0],
        [0, 9, 1.0],
        [0, 10, 1.0],
        [0, 11, 1.0],
        [0, 12, 1.0],
        [1, 2, 1.0],
        [7, 8, 1.0]
      ]
    }
  }
}"#;

pub(super) const HUB_VACCINATION_CHALLENGE_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Super-Spreader Hub Vaccination",
    "domain": "epidemiology",
    "timestamp": "2026-11-21T00:00:00Z"
  },
  "config": {
    "num_nodes": 72,
    "beta": 0.16,
    "gamma": 0.05,
    "seed": 20261121
  }
}"#;

pub(super) const BRIDGE_CUT_CHALLENGE_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Community Bridge Quarantine",
    "domain": "epidemiology",
    "timestamp": "2026-11-21T00:00:00Z"
  },
  "config": {
    "num_nodes": 56,
    "beta": 0.22,
    "gamma": 0.04,
    "seed": 20261122
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "network_propagation_starter",
        title: "Graph Epidemic Spread",
        description: "Stochastic SIR contagion propagation across a random geometric contact network.",
        category: "Network Epidemiology",
        icon: "🕸️",
        domain: "epidemiology",
        tool_name: Some("NetworkPropagationTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "hub_spoke_superspreaders",
        title: "Hub-and-Spoke Superspreaders",
        description: "High degree-variance star contact network driving R₀_het > 1 despite subcritical mean-field β/γ.",
        category: "Network Epidemiology",
        icon: "💥",
        domain: "epidemiology",
        tool_name: Some("NetworkPropagationTool"),
        preset_generator: || HUB_SPOKE_SUPERSPREADERS_JSON,
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "network_propagation_hub_vaccination",
        title: "Super-Spreader Hub Vaccination",
        description: "Immunize up to 5 high-degree hubs on a seeded geometric contact network to collapse R₀.",
        category: "Containment Challenges",
        icon: "💉",
        domain: "epidemiology",
        tool_name: Some("NetworkPropagationTool"),
        preset_generator: || HUB_VACCINATION_CHALLENGE_JSON,
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "network_propagation_bridge_cut",
        title: "Community Bridge Quarantine",
        description: "Quarantine up to 5 inter-cluster bridge edges on a seeded contact graph to halt contagion spread.",
        category: "Containment Challenges",
        icon: "✂️",
        domain: "epidemiology",
        tool_name: Some("NetworkPropagationTool"),
        preset_generator: || BRIDGE_CUT_CHALLENGE_JSON,
    }
}

fn validate_unique_indices(items: &[usize], label: &str) -> Result<Vec<usize>, String> {
    let mut seen = std::collections::HashSet::with_capacity(items.len());
    for &idx in items {
        if !seen.insert(idx) {
            return Err(format!("Duplicate index {idx} in {label}"));
        }
    }
    let mut sorted = items.to_vec();
    sorted.sort_unstable();
    Ok(sorted)
}

fn apply_validated_interventions(
    candidate: &mut math_explorer::epidemiology::networks::NetworkEpidemicModel,
    vax_sorted: &[usize],
    edge_sorted: &[usize],
) -> Result<(), String> {
    use math_explorer::epidemiology::networks::NodeState;
    for &node in vax_sorted {
        if node >= candidate.num_nodes() {
            return Err(format!("Vaccinated node index {node} out of bounds"));
        }
        if candidate.patient_zero() == Some(node)
            || candidate.states()[node] != NodeState::Susceptible
        {
            return Err(format!("Cannot vaccinate patient zero (Node {node})"));
        }
        candidate
            .set_node_vaccinated(node, true)
            .map_err(|e| e.to_string())?;
    }
    for &edge_idx in edge_sorted {
        let &[u, v] = candidate
            .edges()
            .get(edge_idx)
            .ok_or_else(|| format!("Quarantined edge index {edge_idx} out of bounds"))?;
        candidate
            .set_edge_quarantined(u, v, true)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn validate_net_prop_bounds(s: &super::NetPropState) -> Result<(Vec<usize>, Vec<usize>), String> {
    use crate::app::bus::{MAX_EPIDEMIC_NODE_BUDGET, SESSION_MAX_BUS_EDGES, SESSION_MAX_BUS_NODES};
    let has_graph = s.seeded_graph.is_some() || s.frozen_graph.is_some();
    let nodes_ok = if has_graph {
        (1..=MAX_EPIDEMIC_NODE_BUDGET).contains(&s.num_nodes)
    } else {
        (10..=200).contains(&s.num_nodes)
    };
    if !nodes_ok
        || !s.beta.is_finite()
        || !(0.0..=1.0).contains(&s.beta)
        || !s.gamma.is_finite()
        || !(0.0..=1.0).contains(&s.gamma)
        || s.budget > super::MAX_CONTAINMENT_BUDGET
    {
        return Err("Network propagation parameters out of bounds".into());
    }
    if s.vaccinated_nodes
        .len()
        .saturating_add(s.quarantined_edges.len())
        > s.budget
    {
        return Err("Containment interventions exceed configured budget".into());
    }
    if let Some(ref g) = s.seeded_graph {
        g.validate(SESSION_MAX_BUS_NODES, SESSION_MAX_BUS_EDGES)?;
    }
    if let Some(ref g) = s.frozen_graph {
        g.validate(SESSION_MAX_BUS_NODES, SESSION_MAX_BUS_EDGES)?;
    }
    let vax_sorted = validate_unique_indices(&s.vaccinated_nodes, "vaccinated_nodes")?;
    let edge_sorted = validate_unique_indices(&s.quarantined_edges, "quarantined_edges")?;
    Ok((vax_sorted, edge_sorted))
}

impl super::NetworkPropagationTool {
    pub(super) fn load_validated_state_json(&mut self, state: &str) -> Result<(), String> {
        use crate::app::bus::{TopologySource, MAX_EPIDEMIC_NODE_BUDGET};
        use math_explorer::epidemiology::networks::NetworkEpidemicModel;
        use std::sync::Arc;

        let s: super::NetPropState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid network propagation state: {e}"))?;
        let (vax_sorted, edge_sorted) = validate_net_prop_bounds(&s)?;
        let mut candidate_rng = oxidize_core::rng::OxidizeRng::new(s.seed);
        let graph_opt = s.frozen_graph.or_else(|| s.seeded_graph.clone());
        let (mut candidate, active_shared, clamped_orig, applied_rev) =
            if let Some(graph) = graph_opt {
                let shared = Arc::new(graph);
                let (clamped, orig) = shared.clamped_to_budget(MAX_EPIDEMIC_NODE_BUDGET);
                let built =
                    super::bus_adapter::build_model_from_shared_graph(&clamped, s.beta, s.gamma)?;
                (built, Some(clamped), orig, shared.revision)
            } else {
                let built = NetworkEpidemicModel::new_with_rng(
                    s.num_nodes,
                    s.beta,
                    s.gamma,
                    &mut candidate_rng,
                );
                (built, None, None, 0)
            };
        apply_validated_interventions(&mut candidate, &vax_sorted, &edge_sorted)?;
        self.model = candidate;
        self.local_num_nodes = s.num_nodes.clamp(10, 200);
        self.topology_source = s.topology_source;
        self.synced_bus_revision = None;
        self.last_upstream_graph_rev = 0;
        self.upstream_linked = false;
        self.rng = candidate_rng;
        self.seed = s.seed;
        self.budget = s.budget;
        self.vaccinated_nodes = vax_sorted;
        self.quarantined_edges = edge_sorted;
        self.is_running = s.is_running;
        self.follow_workspace_graph = s.follow_workspace_graph;
        self.seeded_graph = s.seeded_graph;
        self.active_shared_graph = active_shared;
        self.clamped_source_nodes = clamped_orig;
        self.applied_bus_revision = applied_rev;
        self.pending_seed_publish = self.seeded_graph.is_some()
            && !self.is_challenge_locked()
            && self.topology_source == TopologySource::SharedBus;
        self.rebuild_baseline_twin();
        self.enforce_challenge_locks();
        self.clamp_focus_indices();
        self.reset_empirical_trace();
        #[cfg(test)]
        {
            self.sim_steps = 0;
        }
        self.bump_revision();
        Ok(())
    }
}
