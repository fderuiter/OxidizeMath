//! Pure-UI application primitives shared by framework modules and `math_explorer_gui`.

pub mod academic_domain;
pub mod data_bus;
pub mod dataflow_bus;
/// Semantic color palette tokens derived from active egui visuals.
pub mod palette;
pub mod session;
pub mod sim_bus;
/// Theme mode selection, WCAG contrast helpers, and DOM theme synchronization.
pub mod theme;
pub mod viewport;

pub use academic_domain::AcademicDomain;
pub use palette::{SemanticPalette, DARK_PALETTE, HIGH_CONTRAST_PALETTE, LIGHT_PALETTE};
pub use sim_bus::{SharedSimulationBus, TopologySource};
pub use theme::{contrast_ratio, contrasting_text_color, paint_focus_outline, ThemeMode};
pub use viewport::{ComparisonSyncConfig, ViewportLayout};
