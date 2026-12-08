//! Command-palette tool metadata scoring and search helpers.

#[path = "command_palette_theory_index.rs"]
mod theory_index;

#[path = "command_palette_scoring.rs"]
mod scoring;

pub use scoring::{format_domain_title, fuzzy_match_score, score_tool_metadata};
