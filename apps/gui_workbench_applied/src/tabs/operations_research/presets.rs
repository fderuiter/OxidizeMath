#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::engine_inv_net::{InventoryCache, NetworkCache};
use super::engine_route_sched::{RoutingCache, SchedulingCache};
use super::state::{OrState, OrView};
use crate::framework::StarterPresetMetadata;

/// `PRESET_OR_INVENTORY` (a constant).
pub const PRESET_OR_INVENTORY: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "OR Inventory - EOQ, (Q,R), Wagner-Whitin & (s,S) MDP",
    "domain": "operations_research",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "Inventory",
    "demand_rate": 1800.0,
    "setup_cost": 75.0,
    "holding_cost": 3.0,
    "shortage_cost": 15.0,
    "lead_time": 5.0,
    "lead_time_std": 22.0,
    "service_level": 0.96,
    "ar1_rho": 0.55,
    "moving_avg_window": 8,
    "mdp_max_inventory": 12,
    "network_target_flow": 12.0,
    "knapsack_capacity": 15,
    "facility_opening_scale": 1.0,
    "assignment_cost_scale": 1.0,
    "routing_nodes": 8,
    "vehicle_capacity": 25.0,
    "tw_slack": 20.0,
    "routing_seed": 42,
    "job_count": 6,
    "resource_capacity": 4,
    "duration_scale": 1.0,
    "selected_task": 0
  }
}"#;

/// `PRESET_OR_NETWORK` (a constant).
pub const PRESET_OR_NETWORK: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "OR Network - Min-Cost Flow, Assignment & Facility Location",
    "domain": "operations_research",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "Network",
    "demand_rate": 1200.0,
    "setup_cost": 60.0,
    "holding_cost": 2.5,
    "shortage_cost": 12.0,
    "lead_time": 4.0,
    "lead_time_std": 18.0,
    "service_level": 0.95,
    "ar1_rho": 0.45,
    "moving_avg_window": 6,
    "mdp_max_inventory": 10,
    "network_target_flow": 16.0,
    "knapsack_capacity": 20,
    "facility_opening_scale": 1.25,
    "assignment_cost_scale": 1.15,
    "routing_nodes": 8,
    "vehicle_capacity": 25.0,
    "tw_slack": 20.0,
    "routing_seed": 42,
    "job_count": 6,
    "resource_capacity": 4,
    "duration_scale": 1.0,
    "selected_task": 0
  }
}"#;

/// `PRESET_OR_ROUTING` (a constant).
pub const PRESET_OR_ROUTING: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "OR Routing - Held-Karp TSP, Clarke-Wright CVRP & VRPTW",
    "domain": "operations_research",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "Routing",
    "demand_rate": 1200.0,
    "setup_cost": 60.0,
    "holding_cost": 2.5,
    "shortage_cost": 12.0,
    "lead_time": 4.0,
    "lead_time_std": 18.0,
    "service_level": 0.95,
    "ar1_rho": 0.45,
    "moving_avg_window": 6,
    "mdp_max_inventory": 10,
    "network_target_flow": 12.0,
    "knapsack_capacity": 15,
    "facility_opening_scale": 1.0,
    "assignment_cost_scale": 1.0,
    "routing_nodes": 9,
    "vehicle_capacity": 30.0,
    "tw_slack": 25.0,
    "routing_seed": 77,
    "job_count": 6,
    "resource_capacity": 4,
    "duration_scale": 1.0,
    "selected_task": 0
  }
}"#;

/// `PRESET_OR_SCHEDULING` (a constant).
pub const PRESET_OR_SCHEDULING: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "OR Scheduling - Critical Path Construction Schedule",
    "domain": "operations_research",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "view": "Scheduling",
    "demand_rate": 1200.0,
    "setup_cost": 60.0,
    "holding_cost": 2.5,
    "shortage_cost": 12.0,
    "lead_time": 4.0,
    "lead_time_std": 18.0,
    "service_level": 0.95,
    "ar1_rho": 0.45,
    "moving_avg_window": 6,
    "mdp_max_inventory": 10,
    "network_target_flow": 12.0,
    "knapsack_capacity": 15,
    "facility_opening_scale": 1.0,
    "assignment_cost_scale": 1.0,
    "routing_nodes": 8,
    "vehicle_capacity": 25.0,
    "tw_slack": 20.0,
    "routing_seed": 42,
    "job_count": 8,
    "resource_capacity": 5,
    "duration_scale": 1.25,
    "selected_task": 0
  }
}"#;

inventory::submit! {
    StarterPresetMetadata {
        id: "or_inventory_eoq_mdp",
        title: "Inventory Control & (s, S) MDP",
        description: "Compare EOQ, (Q, R) safety stock, Wagner-Whitin dynamic lot sizing, Howard MDP (s, S) policy, newsvendor, and bullwhip amplification.",
        category: "Operations Research",
        icon: "📦",
        domain: "operations_research",
        tool_name: Some("OrWorkbenchTool"),
        preset_generator: || PRESET_OR_INVENTORY,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "or_network_flow_facility",
        title: "Network Flow & Facility Location",
        description: "Solve Hungarian linear assignment, successive shortest-path min-cost flow, 0-1 knapsack, and 1-swap uncapacitated facility location.",
        category: "Operations Research",
        icon: "🕸",
        domain: "operations_research",
        tool_name: Some("OrWorkbenchTool"),
        preset_generator: || PRESET_OR_NETWORK,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "or_routing_tsp_cvrp_vrptw",
        title: "Vehicle Routing (TSP / CVRP / VRPTW)",
        description: "Compare exact Held-Karp TSP, 2-opt tour improvement, Clarke-Wright capacitated routing, and Solomon time-window routes.",
        category: "Operations Research",
        icon: "🚚",
        domain: "operations_research",
        tool_name: Some("OrWorkbenchTool"),
        preset_generator: || PRESET_OR_ROUTING,
    }
}

inventory::submit! {
    StarterPresetMetadata {
        id: "or_scheduling_cpm_rcpsp",
        title: "Critical Path & Project Scheduling",
        description: "Analyze Critical Path Method (CPM) Gantt slacks, Johnson 2-machine flow-shop, disjunctive job-shop, and serial RCPSP schedules.",
        category: "Operations Research",
        icon: "📅",
        domain: "operations_research",
        tool_name: Some("OrWorkbenchTool"),
        preset_generator: || PRESET_OR_SCHEDULING,
    }
}

/// Formats a CSV audit summary for the active Operations Research view.
pub fn format_or_csv(
    state: &OrState,
    inv: Option<&InventoryCache>,
    net: Option<&NetworkCache>,
    route: Option<&RoutingCache>,
    sched: Option<&SchedulingCache>,
) -> String {
    let mut out = String::from("view,metric,value\n");
    match state.view {
        OrView::Inventory => {
            if let Some(c) = inv {
                out.push_str(&format!(
                    "Inventory,EOQ_Q,{:.4}\nInventory,EOQ_TotalCost,{:.4}\nInventory,QR_ReorderPoint,{:.4}\nInventory,WagnerWhitin_Cost,{:.4}\nInventory,Newsvendor_Q,{:.4}\nInventory,Bullwhip_Ratio,{:.4}\n",
                    c.eoq_q, c.eoq_cost, c.qr_reorder_point, c.ww_total_cost, c.newsvendor_q, c.bullwhip_ratio
                ));
            }
        }
        OrView::Network => {
            if let Some(c) = net {
                out.push_str(&format!(
                    "Network,Hungarian_Cost,{:.4}\nNetwork,MinCostFlow_Flow,{:.4}\nNetwork,MinCostFlow_Cost,{:.4}\nNetwork,Knapsack_Value,{:.4}\nNetwork,Facility_Cost,{:.4}\n",
                    c.hungarian_cost, c.mcf_total_flow, c.mcf_total_cost, c.knapsack_value, c.facility_cost
                ));
            }
        }
        OrView::Routing => {
            if let Some(c) = route {
                out.push_str(&format!(
                    "Routing,TSP_HeldKarp_Cost,{:.4}\nRouting,TSP_2Opt_Cost,{:.4}\nRouting,CVRP_Cost,{:.4}\nRouting,VRPTW_Cost,{:.4}\n",
                    c.tsp_cost, c.two_opt_cost, c.cvrp_cost, c.vrptw_cost
                ));
            }
        }
        OrView::Scheduling => {
            if let Some(c) = sched {
                out.push_str(&format!(
                    "Scheduling,CPM_Makespan,{:.4}\nScheduling,Critical_Tasks,{}\nScheduling,Max_Slack,{:.4}\nScheduling,Johnson_Makespan,{:.4}\nScheduling,JobShop_Makespan,{:.4}\nScheduling,RCPSP_Makespan,{}\n",
                    c.cpm_makespan, c.critical_count, c.max_slack, c.johnson_makespan, c.job_shop_makespan, c.rcpsp_makespan
                ));
            }
        }
    }
    out
}

// [cite:or]
