//! Declarative metadata macros for GUI tool theory descriptions and regime atlas legends.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

/// Constructs a `std::collections::HashMap<String, String>` of parameter descriptions
/// for [`oxidizemath::scientific_metadata::theory::TheoryDescribable::available_descriptions`].
///
/// # Example
/// ```text
/// theory_descriptions! {
///     "scale" => "Multiplier applied to 3D Gaussian principal axis scales.",
///     "opacity_threshold" => "Minimum opacity threshold below which splats are pruned.",
/// }
/// ```
#[macro_export]
macro_rules! theory_descriptions {
    ($($key:expr => $desc:expr),* $(,)?) => {{
        let mut map = ::std::collections::HashMap::new();
        $(
            map.insert(::std::string::String::from($key), ::std::string::String::from($desc));
        )*
        map
    }};
}

/// Constructs a `Vec<(&'static str, eframe::egui::Color32)>` legend for a
/// [`crate::async_sim::atlas::RegimeCartographer::legend_entries`] implementation.
///
/// Supports either an enum variant list (using `.label()` and `r as u8`) or explicit
/// `(label, regime_code)` tuples.
///
/// # Example
/// ```text
/// atlas_legend!(
///     high_contrast,
///     intensity = 0.7;
///     [
///         AttractorRegime::EquilibriumSink,
///         AttractorRegime::PeriodicOrHopf,
///         AttractorRegime::StrangeAttractor,
///         AttractorRegime::UnboundedFlow,
///     ]
/// )
/// ```
#[macro_export]
macro_rules! atlas_legend {
    ($high_contrast:expr, intensity = $intensity:expr; [$($variant:expr),+ $(,)?]) => {{
        let variants = [$($variant),+];
        let total = variants.len() as u8;
        variants
            .into_iter()
            .map(|regime| {
                (
                    regime.label(),
                    $crate::async_sim::atlas::atlas_regime_color(
                        regime as u8,
                        total,
                        $intensity,
                        $high_contrast,
                    ),
                )
            })
            .collect::<::std::vec::Vec<(&'static str, ::eframe::egui::Color32)>>()
    }};
    ($high_contrast:expr; [$($variant:expr),+ $(,)?]) => {
        $crate::atlas_legend!($high_contrast, intensity = 0.7; [$($variant),+])
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_theory_descriptions_macro_builds_expected_map() {
        let map = crate::theory_descriptions! {
            "sigma" => "Prandtl number",
            "rho" => "Rayleigh number",
        };
        assert_eq!(map.len(), 2);
        assert_eq!(map.get("sigma").map(String::as_str), Some("Prandtl number"));
        assert_eq!(map.get("rho").map(String::as_str), Some("Rayleigh number"));
    }

    #[test]
    fn test_atlas_legend_macro_builds_expected_entries() {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum DemoRegime {
            Stable = 0,
            Chaotic = 1,
        }
        impl DemoRegime {
            const fn label(self) -> &'static str {
                match self {
                    Self::Stable => "Stable",
                    Self::Chaotic => "Chaotic",
                }
            }
        }
        let entries = crate::atlas_legend!(false; [DemoRegime::Stable, DemoRegime::Chaotic]);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, "Stable");
        assert_eq!(entries[1].0, "Chaotic");
    }
}
