//! Declarative macros for theory metadata, parameter atlas legends, and tool capability defaults.

/// Implements [`oxidizemath::crate::scientific_metadata::theory::TheoryDescribable`] for a GUI tool type
/// from concise static metadata fields, eliminating boilerplate trait blocks across domain tabs.
///
/// # Example
/// ```text
/// theory_descriptions! {
///     for MyTool {
///         title: "My Solver",
///         formula: "dx/dt = -k x",
///         summary: "First-order exponential decay.",
///         paper_reference: "my_paper.tex",
///         parameters: [
///             ("k", "Decay rate", "1/s", (0.0, 10.0), 1.0),
///         ],
///     }
/// }
/// ```
#[macro_export]
macro_rules! theory_descriptions {
    (
        for $ty:ty {
            title: $title:expr,
            formula: $formula:expr,
            summary: $summary:expr,
            paper_reference: $paper:expr
            $(, equations: [$($eq_label:expr => $eq_tex:expr),* $(,)?])?
            $(, parameters: [$(( $p_key:expr, $p_name:expr, $p_unit:expr, ($p_min:expr, $p_max:expr), $p_default:expr )),* $(,)?])?
            $(,)?
        }
    ) => {
        impl $crate::scientific_metadata::theory::TheoryDescribable for $ty {
            fn theory_title(&self) -> &'static str {
                $title
            }

            fn theory_formula(&self) -> &'static str {
                $formula
            }

            fn theory_summary(&self) -> &'static str {
                $summary
            }

            fn paper_reference(&self) -> &'static str {
                $paper
            }

            $(
                fn theory_equations(&self) -> Vec<(&'static str, &'static str)> {
                    vec![$(($eq_label, $eq_tex)),*]
                }
            )?

            $(
                fn theory_parameters(&self) -> Vec<$crate::scientific_metadata::theory::ParameterConstraint> {
                    vec![
                        $(
                            $crate::scientific_metadata::theory::ParameterConstraint {
                                key: $p_key,
                                label: $p_name,
                                unit: $p_unit,
                                min: $p_min,
                                max: $p_max,
                                default: $p_default,
                            }
                        ),*
                    ]
                }
            )?
        }
    };
}

/// Builds a typed `Vec<AtlasLegendEntry>` for 2D parameter atlas regime legends.
#[macro_export]
macro_rules! atlas_legend {
    (
        $(
            ($label:expr, $color:expr, $description:expr)
        ),* $(,)?
    ) => {
        vec![
            $(
                $crate::macros::AtlasLegendEntry {
                    label: $label,
                    color: $color,
                    description: $description,
                }
            ),*
        ]
    };
}

/// A single regime swatch entry produced by [`atlas_legend!`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasLegendEntry {
    /// Short regime name shown next to the color swatch.
    pub label: &'static str,
    /// Swatch RGB color.
    pub color: eframe::egui::Color32,
    /// Concise physical or mathematical interpretation of the regime.
    pub description: &'static str,
}

/// Generates default implementations for any subset of the 7 [`crate::framework`] capability subtraits.
///
/// Supported capability identifiers: `input`, `persistence`, `atlas`, `challenge`, `exporter`,
/// `stepping`, `sonifier`, or `all`.
#[macro_export]
macro_rules! impl_default_tool_capabilities {
    ($ty:ty : all) => {
        $crate::impl_default_tool_capabilities!(
            $ty : input, persistence, atlas, challenge, exporter, stepping, sonifier
        );
    };
    ($ty:ty : $($cap:ident),+ $(,)?) => {
        $(
            $crate::impl_default_tool_capabilities!(@one $ty, $cap);
        )+
    };
    (@one $ty:ty, input) => {
        impl $crate::framework::ToolInputTarget for $ty {}
    };
    (@one $ty:ty, persistence) => {
        impl $crate::framework::ToolPersistence for $ty {}
    };
    (@one $ty:ty, atlas) => {
        impl $crate::framework::ToolAtlasProvider for $ty {}
    };
    (@one $ty:ty, challenge) => {
        impl $crate::framework::ToolChallengeHost for $ty {}
    };
    (@one $ty:ty, exporter) => {
        impl $crate::framework::ToolExporter for $ty {}
    };
    (@one $ty:ty, stepping) => {
        impl $crate::framework::ToolStepping for $ty {}
    };
    (@one $ty:ty, sonifier) => {
        impl $crate::framework::ToolSonifier for $ty {}
    };
}

#[cfg(test)]
mod tests {
    use eframe::egui::Color32;

    #[test]
    fn atlas_legend_macro_builds_entries() {
        let entries = atlas_legend![
            ("Periodic", Color32::from_rgb(30, 120, 200), "Limit cycle"),
            (
                "Chaotic",
                Color32::from_rgb(220, 60, 40),
                "Positive Lyapunov"
            ),
        ];
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].label, "Periodic");
        assert_eq!(entries[1].description, "Positive Lyapunov");
    }
}
