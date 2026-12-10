#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use oxidizemath::or::routing::HELD_KARP_MAX_NODES;
use serde::{Deserialize, Serialize};

/// Active Operations Research workbench model view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OrView {
    Inventory,
    Network,
    Routing,
    #[default]
    Scheduling,
}

impl OrView {
    pub const ALL: [Self; 4] = [
        Self::Inventory,
        Self::Network,
        Self::Routing,
        Self::Scheduling,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Inventory => "Inventory",
            Self::Network => "Network",
            Self::Routing => "Routing",
            Self::Scheduling => "Scheduling",
        }
    }
}

/// Serializable state for the Operations Research Workbench (`#tab=operations_research`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrState {
    pub view: OrView,
    // Inventory
    pub demand_rate: f64,
    pub setup_cost: f64,
    pub holding_cost: f64,
    pub shortage_cost: f64,
    pub lead_time: f64,
    pub lead_time_std: f64,
    pub service_level: f64,
    pub ar1_rho: f64,
    pub moving_avg_window: usize,
    pub mdp_max_inventory: usize,
    // Network
    pub network_target_flow: f64,
    pub knapsack_capacity: usize,
    pub facility_opening_scale: f64,
    pub assignment_cost_scale: f64,
    // Routing
    pub routing_nodes: usize,
    pub vehicle_capacity: f64,
    pub tw_slack: f64,
    pub routing_seed: u64,
    // Scheduling
    pub job_count: usize,
    pub resource_capacity: usize,
    pub duration_scale: f64,
    pub selected_task: usize,
}

impl Default for OrState {
    fn default() -> Self {
        Self {
            view: OrView::Scheduling,
            demand_rate: 1200.0,
            setup_cost: 60.0,
            holding_cost: 2.5,
            shortage_cost: 12.0,
            lead_time: 4.0,
            lead_time_std: 18.0,
            service_level: 0.95,
            ar1_rho: 0.45,
            moving_avg_window: 6,
            mdp_max_inventory: 10,
            network_target_flow: 12.0,
            knapsack_capacity: 15,
            facility_opening_scale: 1.0,
            assignment_cost_scale: 1.0,
            routing_nodes: 8,
            vehicle_capacity: 25.0,
            tw_slack: 20.0,
            routing_seed: 42,
            job_count: 6,
            resource_capacity: 4,
            duration_scale: 1.0,
            selected_task: 0,
        }
    }
}

impl OrState {
    /// Checks that all floating-point parameters are finite.
    pub fn has_finite_parameters(&self) -> bool {
        [
            self.demand_rate,
            self.setup_cost,
            self.holding_cost,
            self.shortage_cost,
            self.lead_time,
            self.lead_time_std,
            self.service_level,
            self.ar1_rho,
            self.network_target_flow,
            self.facility_opening_scale,
            self.assignment_cost_scale,
            self.vehicle_capacity,
            self.tw_slack,
            self.duration_scale,
        ]
        .iter()
        .all(|v| v.is_finite())
    }

    /// Validates parameter ranges before accepting deserialized or imported state.
    pub fn validate(&self) -> Result<(), crate::GuiError> {
        if !self.has_finite_parameters() {
            return Err("Operations Research parameters must all be finite".into());
        }
        if !(10.0..=50_000.0).contains(&self.demand_rate)
            || !(1.0..=2_000.0).contains(&self.setup_cost)
            || !(0.1..=200.0).contains(&self.holding_cost)
            || !(0.5..=500.0).contains(&self.shortage_cost)
            || !(0.5..=30.0).contains(&self.lead_time)
            || !(0.1..=500.0).contains(&self.lead_time_std)
            || !(0.50..=0.999).contains(&self.service_level)
            || !(-0.9..=0.95).contains(&self.ar1_rho)
            || !(2..=24).contains(&self.moving_avg_window)
            || !(4..=20).contains(&self.mdp_max_inventory)
        {
            return Err("Inventory parameter out of valid bounds".into());
        }
        if !(1.0..=50.0).contains(&self.network_target_flow)
            || !(3..=40).contains(&self.knapsack_capacity)
            || !(0.2..=5.0).contains(&self.facility_opening_scale)
            || !(0.2..=5.0).contains(&self.assignment_cost_scale)
        {
            return Err("Network optimization parameter out of valid bounds".into());
        }
        if !(3..=HELD_KARP_MAX_NODES).contains(&self.routing_nodes) {
            return Err(crate::GuiError::from(format!(
                "Routing node count {} exceeds Held-Karp limit [3, {HELD_KARP_MAX_NODES}]",
                self.routing_nodes
            )));
        }
        if !(10.0..=200.0).contains(&self.vehicle_capacity)
            || !(5.0..=120.0).contains(&self.tw_slack)
        {
            return Err("Routing capacity or time-window parameter out of bounds".into());
        }
        if !(3..=12).contains(&self.job_count)
            || !(1..=12).contains(&self.resource_capacity)
            || !(0.25..=4.0).contains(&self.duration_scale)
        {
            return Err("Scheduling parameter out of valid bounds".into());
        }
        Ok(())
    }
}

// [cite:or]
