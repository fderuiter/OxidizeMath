// [cite:or]
//! Inventory control solvers: EOQ, `(Q, R)`, Wagner-Whitin, `DiscreteMdp` `(s, S)`, newsvendor, and bullwhip effect.

mod lot_sizing;
mod mdp_ss;
mod stochastic;

pub use lot_sizing::{
    EoqResult, QrPolicyResult, WagnerWhitinResult, solve_eoq, solve_qr_policy, solve_wagner_whitin,
    solve_wagner_whitin_in_place,
};
pub use mdp_ss::{
    InventoryMdp, SsPolicyResult, SsPolicySummary, solve_ss_policy_mdp,
    solve_ss_policy_mdp_in_place,
};
pub use stochastic::{
    BullwhipResult, NewsvendorResult, compute_bullwhip_ratio, compute_multi_echelon_bullwhip,
    solve_newsvendor_empirical, solve_newsvendor_normal,
};
