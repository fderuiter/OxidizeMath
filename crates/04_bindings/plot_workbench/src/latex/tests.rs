use super::*;
use egui::{Align, Color32, FontFamily, FontId};

fn test_font() -> FontId {
    FontId::new(14.0, FontFamily::Proportional)
}

#[test]
fn test_latex_box_ast_creation() {
    let font = test_font();
    let color = Color32::WHITE;

    let box_frac = parse_latex_to_box(r"\frac{a}{b}", &font, color).unwrap();
    match box_frac {
        MathBox::Fraction {
            numerator,
            denominator,
        } => {
            assert_eq!(
                *numerator,
                MathBox::Text {
                    text: "a".into(),
                    font_id: font.clone(),
                    color,
                    italics: true
                }
            );
            assert_eq!(
                *denominator,
                MathBox::Text {
                    text: "b".into(),
                    font_id: font.clone(),
                    color,
                    italics: true
                }
            );
        }
        _ => panic!("Expected MathBox::Fraction"),
    }

    let box_sqrt = parse_latex_to_box(r"\sqrt{x}", &font, color).unwrap();
    match box_sqrt {
        MathBox::Sqrt(radicand) => {
            assert_eq!(
                *radicand,
                MathBox::Text {
                    text: "x".into(),
                    font_id: font.clone(),
                    color,
                    italics: true
                }
            );
        }
        _ => panic!("Expected MathBox::Sqrt"),
    }
}

#[test]
fn test_latex_symbol_substitution() {
    let font = test_font();
    let job = parse_latex_with_font(r"\alpha + \beta = \gamma", font, Color32::WHITE);
    assert_eq!(job.text, "α + β = γ");
}

#[test]
fn test_latex_superscript_and_subscript() {
    let font = test_font();
    let color = Color32::WHITE;

    let job_super = parse_latex_with_font("x^2", font.clone(), color);
    assert_eq!(job_super.text, "x2");
    assert_eq!(job_super.sections.len(), 2);
    assert_eq!(job_super.sections[0].format.valign, Align::Center);
    assert_eq!(job_super.sections[1].format.valign, Align::Min);

    let job_sub = parse_latex_with_font("y_1", font.clone(), color);
    assert_eq!(job_sub.text, "y1");
    assert_eq!(job_sub.sections.len(), 2);
    assert_eq!(job_sub.sections[0].format.valign, Align::Center);
    assert_eq!(job_sub.sections[1].format.valign, Align::Max);
}

#[test]
fn test_latex_fraction() {
    let font = test_font();
    let job = parse_latex_with_font(r"\frac{dy}{dt}", font, Color32::WHITE);
    assert!(job.text.contains("dy") && job.text.contains("dt"));
    assert!(job.text.contains("──"));
}

#[test]
fn test_latex_functions_and_text() {
    let font = test_font();

    let job_func = parse_latex_with_font(r"\sin(x)", font.clone(), Color32::WHITE);
    assert_eq!(job_func.text, "sin(x)");
    assert!(!job_func.sections[0].format.italics);

    let job_text = parse_latex_with_font(r"\text{Speed} v", font, Color32::WHITE);
    assert_eq!(job_text.text, "Speed v");
}

#[test]
fn test_latex_inline_math() {
    let font = test_font();
    let job = parse_latex_with_font("Time $t$ (s)", font, Color32::WHITE);
    assert_eq!(job.text, "Time t (s)");
}

#[test]
fn test_latex_fallback_invalid_syntax() {
    let font = test_font();

    let job_unclosed_brace = parse_latex_with_font(r"\frac{a}{b", font.clone(), Color32::WHITE);
    assert_eq!(job_unclosed_brace.text, r"\frac{a}{b");

    let job_unclosed_dollar = parse_latex_with_font("Time $t", font, Color32::WHITE);
    assert!(!job_unclosed_dollar.text.is_empty());
}

#[test]
fn test_latex_empty_string() {
    let font = test_font();
    let job = parse_latex_with_font("", font, Color32::WHITE);
    assert!(job.text.is_empty());
    assert!(job.sections.is_empty());
}

#[test]
fn test_generate_latex_2d_box_layout_screenshot() {
    let ctx = egui::Context::default();
    let _ = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                render_math_label(
                    ui,
                    r"\frac{a}{b} + \sqrt{x^2+1}",
                    TextStyle::Heading,
                    Color32::WHITE,
                );
                render_math_label(
                    ui,
                    r"\beta=0.20, \gamma=0.10, N=1000",
                    TextStyle::Body,
                    Color32::WHITE,
                );
            })
        });
    });

    let datasets = vec![(
        r"\frac{a}{b} + \sqrt{x^2+1}".to_string(),
        vec![[0.0, 0.0], [1.0, 1.0]],
    )];
    let options = crate::export::ExportOptions::default();
    if let Ok(png_bytes) = crate::export::export_custom_png(&datasets, &options) {
        let _ = std::fs::write("/tmp/latex_2d_box_layout.png", png_bytes);
    }
}

#[test]
fn test_nested_sqrt_and_csv_header_output_bounds() {
    let header = format!("{}x{}", r"\sqrt{".repeat(19), "}".repeat(19));
    let datasets = crate::export::parse_csv(&format!("x,{header}\n0,1\n"));
    let job = parse_latex_with_font(&datasets[0].name, test_font(), Color32::WHITE);
    assert!(job.text.chars().count() <= MAX_LAYOUT_CHARS);

    let nested_in_budget = format!("{}x{}", r"\sqrt{".repeat(16), "}".repeat(16));
    let in_budget_job = parse_latex_with_font(&nested_in_budget, test_font(), Color32::WHITE);
    assert_eq!(in_budget_job.text.chars().count(), 2 * 16 + 1);
    assert!(!in_budget_job.text.contains("\u{0305}\u{0305}"));
}

#[cfg(not(target_arch = "wasm32"))]
fn run_with_small_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

#[cfg(target_arch = "wasm32")]
fn run_with_small_stack<F: FnOnce()>(f: F) {
    f();
}

#[test]
fn test_deep_group_recursion_bounded_on_small_stack() {
    let deep = format!("{}x{}", "{".repeat(2500), "}".repeat(2500));
    run_with_small_stack(move || {
        let job = parse_latex_with_font(&deep, FontId::proportional(14.0), Color32::WHITE);
        assert!(job.text.chars().count() <= MAX_FALLBACK_CHARS);
    });

    let deep_under_input_cap = format!("{}x{}", "{".repeat(900), "}".repeat(900));
    assert!(deep_under_input_cap.len() <= MAX_LATEX_INPUT_BYTES);
    run_with_small_stack(move || {
        assert!(
            parse_latex_to_box(
                &deep_under_input_cap,
                &FontId::proportional(14.0),
                Color32::WHITE,
            )
            .is_err()
        );
    });
}

#[test]
fn test_node_budget_and_utf8_fallback_truncation() {
    let font = test_font();
    let many_nodes = "+".repeat(MAX_MATH_BOX_NODES + 10);
    assert!(many_nodes.len() <= MAX_LATEX_INPUT_BYTES);
    assert!(parse_latex_to_box(&many_nodes, &font, Color32::WHITE).is_err());

    let multibyte = "αβγ√∑".repeat(600);
    let job = parse_latex_with_font(&multibyte, font, Color32::WHITE);
    assert_eq!(job.text.chars().count(), MAX_FALLBACK_CHARS);

    let ctx = egui::Context::default();
    let _ = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                render_math_label(ui, &multibyte, TextStyle::Body, Color32::WHITE);
            })
        });
    });
}

#[test]
fn test_direct_math_box_traversal_and_layout_caps() {
    let font = test_font();
    let mut deep_box = MathBox::Text {
        text: "x".repeat(MAX_LAYOUT_CHARS * 2),
        font_id: font.clone(),
        color: Color32::WHITE,
        italics: false,
    };
    let mut job = LayoutJob::default();
    math_box_to_layout_job(&deep_box, &mut job);
    assert_eq!(job.text.chars().count(), MAX_LAYOUT_CHARS);

    let frac_box = MathBox::Fraction {
        numerator: Box::new(deep_box.clone()),
        denominator: Box::new(deep_box.clone()),
    };
    let mut frac_job = LayoutJob::default();
    math_box_to_layout_job(&frac_box, &mut frac_job);
    assert_eq!(frac_job.text.chars().count(), MAX_LAYOUT_CHARS);

    for _ in 0..64 {
        deep_box = MathBox::Sqrt(Box::new(deep_box));
    }
    let ctx = egui::Context::default();
    let _ = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                render_math_box_ui(ui, &deep_box);
            })
        });
    });
}

#[test]
fn test_latex_quantum_symbols_blackboard_and_text_angstrom() {
    let font = test_font();
    let sym_job = parse_latex_with_font(
        r"\hbar \langle S_x \rangle + \dots + 90\deg + \AA",
        font.clone(),
        Color32::WHITE,
    );
    assert_eq!(sym_job.text, "ℏ ⟨ Sx ⟩ + … + 90° + Å");

    let bb_job = parse_latex_with_font(
        r"\mathbb{R} \times \mathbb{N} \times \mathbb{Z} \times \mathbb{Q} \times \mathbb{C}",
        font.clone(),
        Color32::WHITE,
    );
    assert_eq!(bb_job.text, "ℝ × ℕ × ℤ × ℚ × ℂ");

    let crystal_job = parse_latex_with_font(r"a = 5.43\ \text{\AA}", font, Color32::WHITE);
    assert_eq!(crystal_job.text, "a = 5.43 Å");
}

#[test]
fn test_latex_delimiters_and_combining_accents() {
    let font = test_font();
    let delim_job = parse_latex_with_font(
        r"\left( x \right) + \left[ y \right] + \left\{ z \right\} + \left. \frac{a}{b} \right|",
        font.clone(),
        Color32::WHITE,
    );
    assert!(delim_job.text.contains("( x ) + [ y ] + { z } +"));
    assert!(delim_job.text.ends_with('|'));
    assert!(!delim_job.text.contains("left") && !delim_job.text.contains("right"));
    assert!(!delim_job.text.contains('.'));

    let accent_job = parse_latex_with_font(
        r"-\vec{\mu}\cdot\vec{B} + \hat{z} + \bar{g}_{Na} + \dot{x} + \ddot{\mathbf{x}} + \tilde{\psi}",
        font,
        Color32::WHITE,
    );
    assert!(accent_job.text.contains("μ\u{20D7}·B\u{20D7}"));
    assert!(accent_job.text.contains("z\u{0302}"));
    assert!(accent_job.text.contains("g\u{0304}Na"));
    assert!(accent_job.text.contains("x\u{0307}"));
    assert!(accent_job.text.contains("x\u{0308}"));
    assert!(accent_job.text.contains("ψ\u{0303}"));
}

#[test]
fn test_prose_with_inline_math_plain_and_fractions() {
    let font = test_font();
    let citation = "A Quantitative Description of g_na_bar (Hodgkin & Huxley, 1952)";
    let plain_job = parse_prose_with_font(citation, font.clone(), Color32::WHITE);
    assert_eq!(plain_job.text, citation);
    assert!(plain_job.sections.iter().all(|s| !s.format.italics));

    let inline_job = parse_prose_with_font(
        r"Slope $\frac{dy}{dt}$ and ratio $\frac{a + b}{c + d}$ with $\frac{(x + 1)}{2}$.",
        font,
        Color32::WHITE,
    );
    assert_eq!(
        inline_job.text,
        "Slope dy⁄dt and ratio (a + b)⁄(c + d) with (x + 1)⁄2."
    );
    assert!(!inline_job.text.contains('\n') && !inline_job.text.contains('─'));
    assert!(!inline_job.sections[0].format.italics);
}

#[test]
fn test_prose_with_inline_math_fallbacks_and_caps() {
    let font = test_font();
    let unclosed =
        parse_prose_with_font("Unclosed $formula fallback", font.clone(), Color32::WHITE);
    assert_eq!(unclosed.text, "Unclosed $formula fallback");
    assert!(unclosed.sections.iter().all(|s| !s.format.italics));

    let bad_brace = parse_prose_with_font(r"Broken $\frac{a}{b$ end", font.clone(), Color32::WHITE);
    assert_eq!(bad_brace.text, r"Broken $\frac{a}{b$ end");

    let too_many_nodes = format!("Val ${}$", "+".repeat(MAX_MATH_BOX_NODES + 8));
    let capped_nodes = parse_prose_with_font(&too_many_nodes, font.clone(), Color32::WHITE);
    assert_eq!(capped_nodes.text, too_many_nodes);

    let huge_prose = format!("$x$ {}", "αβγ".repeat(900));
    let capped_bytes = parse_prose_with_font(&huge_prose, font, Color32::WHITE);
    assert_eq!(capped_bytes.text.chars().count(), MAX_FALLBACK_CHARS);

    let ctx = egui::Context::default();
    let _ = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                let job = parse_prose_with_inline_math(
                    r"Spin $H = -\vec{\mu}\cdot\vec{B}$ in $\mathbb{R}^3$.",
                    TextStyle::Body,
                    ui,
                    Color32::WHITE,
                );
                assert!(job.text.contains("ℝ3") && job.text.contains("μ\u{20D7}"));
            })
        });
    });
}
