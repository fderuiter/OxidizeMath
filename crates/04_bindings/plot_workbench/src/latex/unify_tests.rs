use super::paint::measure_math_box;
use super::*;
use egui::epaint::text::ByteRangeExt as _;
use egui::{Align, Color32, FontFamily, FontId, TextStyle};

fn test_font() -> FontId {
    FontId::new(14.0, FontFamily::Proportional)
}

fn collect_all_text(b: &MathBox, out: &mut String) {
    match b {
        MathBox::Text { text, .. } => out.push_str(text),
        MathBox::Row(children) => {
            for c in children {
                collect_all_text(c, out);
            }
        }
        MathBox::Aligned(rows) => {
            for row in rows {
                for cell in row {
                    collect_all_text(cell, out);
                }
            }
        }
        MathBox::Fraction {
            numerator,
            denominator,
        } => {
            collect_all_text(numerator, out);
            collect_all_text(denominator, out);
        }
        MathBox::Sqrt(r) => collect_all_text(r, out),
        MathBox::Script { base, sup, sub } => {
            if let Some(b) = base {
                collect_all_text(b, out);
            }
            if let Some(s) = sup {
                collect_all_text(s, out);
            }
            if let Some(s) = sub {
                collect_all_text(s, out);
            }
        }
        MathBox::Delimited {
            open, body, close, ..
        } => {
            out.push_str(open.glyph());
            collect_all_text(body, out);
            out.push_str(close.glyph());
        }
        MathBox::Accent { base, .. } => collect_all_text(base, out),
    }
}

fn assert_aligned_sample_renders(
    ui: &mut Ui,
    font: &FontId,
    single_h: f32,
    idx: usize,
    latex: &str,
) {
    let parsed = parse_latex_to_box(latex, font, Color32::WHITE)
        .unwrap_or_else(|e| panic!("Sample {idx} failed to parse: {e}"));
    let MathBox::Aligned(ref rows) = parsed else {
        panic!("Expected MathBox::Aligned for sample {idx}, got {parsed:?}");
    };
    assert!(!rows.is_empty());

    let mut flat = String::new();
    collect_all_text(&parsed, &mut flat);
    for forbidden in ["\\begin", "\\end", "aligned", "&"] {
        assert!(
            !flat.contains(forbidden),
            "Leaked '{forbidden}' in MathBox text for sample {idx}: {flat}"
        );
    }

    let geom = measure_math_box(ui, &parsed);
    if rows.len() >= 2 {
        assert!(
            geom.size.y > single_h * 1.5,
            "Multi-row aligned block {idx} should stack vertically"
        );
    }

    let spoken = speech::math_box_to_speech(&parsed);
    for forbidden in ["\\begin", "\\end", "aligned", "&", "\\frac"] {
        assert!(
            !spoken.contains(forbidden),
            "Leaked '{forbidden}' in spoken label for sample {idx}: {spoken}"
        );
    }
    let _resp = render_math_label(ui, latex, TextStyle::Body, Color32::WHITE);
}

#[test]
fn test_aligned_environments_parse_measure_and_emit_speech_without_leaks() {
    let font = test_font();
    let samples = [
        "\\begin{aligned}\n\\frac{dy}{dt} &= r y \\left(1 - \\frac{y}{K}\\right) \\\\\ny(0) &= y_0\n\\end{aligned}",
        "\\begin{aligned}\n\\frac{dS}{dt} &= -\\frac{\\beta S I}{N} \\\\\n\\frac{dI}{dt} &= \\frac{\\beta S I}{N} - \\gamma I \\\\\n\\frac{dR}{dt} &= \\gamma I\n\\end{aligned}",
        "\\begin{aligned}\nD(d) &= \\mu \\cdot \\Psi_0 \\cdot e^{-\\mu d}\n\\end{aligned}",
        "\\begin{aligned}\nN_{70}(D, T, I_c) &= \\frac{\\alpha \\cdot D^{\\beta}}{\\exp\\!\\left(\\frac{E_a}{R}\\left(\\frac{1}{T_{\\text{ref}}} - \\frac{1}{T}\\right)\\right) I_c^{\\gamma_c}} \\\\\nC(N) &= 1 - 0.3\\left(\\frac{N}{N_{70}(D, T, I_c)}\\right)^{z}\n\\end{aligned}",
        "\\begin{aligned}\ny(x) &= 1.85 x + 0.42 \\\\\nR^2 &= 0.998500\n\\end{aligned}",
    ];

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let out = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                let single = parse_latex_to_box("y(0) = y_0", &font, Color32::WHITE).unwrap();
                let single_h = measure_math_box(ui, &single).size.y;
                for (idx, latex) in samples.iter().enumerate() {
                    assert_aligned_sample_renders(ui, &font, single_h, idx, latex);
                }
            })
        });
    });

    let tree_update = out
        .platform_output
        .accesskit_update
        .expect("AccessKit update must be emitted");
    let labels: Vec<&str> = tree_update
        .nodes
        .iter()
        .filter_map(|(_, node)| node.label())
        .collect();
    assert!(labels.iter().any(|l| l.contains("dy over dt")));
    assert!(
        labels
            .iter()
            .all(|l| !l.contains("\\begin") && !l.contains("\\end") && !l.contains('&'))
    );
}

#[test]
fn test_aligned_depth_and_length_bounds_are_enforced() {
    let font = test_font();
    let deep = format!(
        "{}x{}",
        "\\begin{aligned}".repeat(MAX_LATEX_DEPTH + 4),
        "\\end{aligned}".repeat(MAX_LATEX_DEPTH + 4)
    );
    assert!(matches!(
        parse_latex_to_box(&deep, &font, Color32::WHITE),
        Err(LatexParseError::DepthLimitExceeded | LatexParseError::NodeBudgetExceeded)
    ));

    let oversized = format!(
        "\\begin{{aligned}}{}\\end{{aligned}}",
        "x &= 1 \\\\ ".repeat(MAX_LATEX_INPUT_BYTES)
    );
    assert_eq!(
        parse_latex_to_box(&oversized, &font, Color32::WHITE),
        Err(LatexParseError::InputTooLong)
    );
}

#[test]
fn test_plain_label_parenthesized_exponents_and_comma_subscripts() {
    let font = test_font();

    for label in [
        "Jet Axis log10(1 + D^(3+alpha)) cos(theta)",
        "Beamed Brightness Factor D(phi)^(3+alpha)",
    ] {
        let job = parse_plot_label_with_font(label, font.clone(), Color32::WHITE);
        assert!(
            job.sections.iter().any(|s| {
                &job.text[s.byte_range.as_usize()] == "3+alpha" && s.format.valign == Align::Min
            }),
            "Expected superscript '3+alpha' in {label:?}, got {:?}",
            job.sections
        );
        assert!(
            !job.text.contains('^'),
            "Raw '^' leaked in {label:?}: {}",
            job.text
        );
    }

    let parrondo = parse_plot_label_with_font(
        "Effective Game A Win Probability p_A = p_A,0 - ε",
        font.clone(),
        Color32::WHITE,
    );
    assert!(
        parrondo.sections.iter().any(|s| {
            &parrondo.text[s.byte_range.as_usize()] == "A,0" && s.format.valign == Align::Max
        }),
        "Expected comma subscript 'A,0', got {:?}",
        parrondo.sections
    );
    assert!(!parrondo.text.contains('_'));

    let tuple = parse_plot_label_with_font("(p_A, ε)", font.clone(), Color32::WHITE);
    assert!(
        tuple.sections.iter().any(|s| {
            &tuple.text[s.byte_range.as_usize()] == "A" && s.format.valign == Align::Max
        })
    );
    assert!(tuple.text.contains(", ε"));

    let nested = parse_prose_with_font("2^{F_{n+1}} * 3^{F_n}", font, Color32::WHITE);
    for raw in ['{', '}', '^', '_'] {
        assert!(
            !nested.text.contains(raw),
            "Nested script leaked '{raw}': {}",
            nested.text
        );
    }
    assert!(nested.text.contains("n+1") && nested.text.contains("Fn"));
}

#[test]
fn test_dollar_free_prose_formats_math_and_preserves_snake_case() {
    let font = test_font();

    for snake in [
        "Check prime_p = 7",
        "expected_growth_rate < 0 && stake_multiplier > 2",
        "A Quantitative Description of g_na_bar (Hodgkin & Huxley, 1952)",
        "Internal p_a_base parameter",
    ] {
        let job = parse_prose_with_font(snake, font.clone(), Color32::WHITE);
        assert_eq!(job.text, snake, "Snake-case prose must remain intact");
        assert!(
            job.sections
                .iter()
                .all(|s| s.format.valign == Align::Center),
            "Snake-case prose must not subscript: {:?}",
            job.sections
        );
    }

    let audited_cases = [
        ("N_{t+1} = N_t * f_j", "t+1"),
        ("Target: |f - f_{m,n}| <= 0.005 Hz", "m,n"),
        ("Enforce Equality a'x = b_eq", "eq"),
        ("KKT Multipliers (μ_i* ≥ 0):", "i"),
        ("Dual Shadow Prices (∂z*/∂b_i):", "i"),
        ("OAR Penalty β_OAR", "OAR"),
        ("Clamps racers onto [w_min, w_max] × [b_min, b_max]", "min"),
        ("Solve weights w* in [0, 6]^4 via L-BFGS-B", "4"),
    ];
    for (input, expected_script) in audited_cases {
        let job = parse_prose_with_font(input, font.clone(), Color32::WHITE);
        assert!(
            !job.text.contains('_') && !job.text.contains('^') && !job.text.contains('{'),
            "Raw math syntax leaked in {input:?}: {}",
            job.text
        );
        assert!(
            job.sections.iter().any(|s| {
                &job.text[s.byte_range.as_usize()] == expected_script
                    && (s.format.valign == Align::Max || s.format.valign == Align::Min)
            }),
            "Expected formatted script '{expected_script}' in {input:?}, got {:?}",
            job.sections
        );
    }

    let poincare = parse_prose_with_font(r"\Delta = \tau^2 / 4", font, Color32::WHITE);
    assert!(poincare.text.contains('Δ') && poincare.text.contains('τ'));
    assert!(!poincare.text.contains('\\') && !poincare.text.contains('^'));
}

#[test]
fn test_format_math_for_speech_plain_english_and_snake_case() {
    let p = format_math_for_speech(r"\Delta = \tau^2 / 4");
    assert_eq!(p, "Delta = tau squared / 4");

    let nested = format_math_for_speech("2^{F_{n+1}} * 3^{F_n}");
    assert!(
        !nested.contains('{')
            && !nested.contains('}')
            && !nested.contains('^')
            && !nested.contains('_')
    );
    assert!(nested.contains("to the power of") && nested.contains("sub"));

    let aligned = format_math_for_speech(
        "\\begin{aligned}\n\\frac{dy}{dt} &= r y \\\\\ny(0) &= y_0\n\\end{aligned}",
    );
    assert!(aligned.contains("dy over dt") && aligned.contains("y sub 0"));
    assert!(!aligned.contains("\\begin") && !aligned.contains('&') && !aligned.contains("\\end"));

    assert_eq!(format_math_for_speech("prime_p = 7"), "prime_p = 7");
    assert_eq!(
        format_math_for_speech("Row 1 of 5: X = 1.2000"),
        "Row 1 of 5: X = 1.2000"
    );

    let oversized = r"\alpha + ".repeat(MAX_LATEX_INPUT_BYTES);
    assert!(format_math_for_speech(&oversized).chars().count() <= MAX_FALLBACK_CHARS);
}

#[test]
fn test_plot_landmark_callout_and_data_table_accesskit_have_no_raw_tex() {
    crate::install_plot_chrome_hooks();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let out = crate::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                egui_plot::Plot::new("poincare_a11y_test")
                    .title(r"Poincaré \Delta = \tau^2 / 4")
                    .show(ui, |plot_ui| {
                        plot_ui.line(egui_plot::Line::new(
                            r"\Delta = \tau^2 / 4",
                            egui_plot::PlotPoints::new(vec![[-2.0, 1.0], [0.0, 0.0], [2.0, 1.0]]),
                        ));
                        plot_ui.callout(egui_plot::Callout::new(
                            egui_plot::PlotPoint::new(1.0, 0.25),
                            r"\Delta = \tau^2 / 4",
                        ));
                    });
            })
        });
    });

    let tree_update = out
        .platform_output
        .accesskit_update
        .expect("AccessKit update must be emitted");
    let plot_doc = tree_update
        .nodes
        .iter()
        .find(|(_, node)| node.role() == egui::accesskit::Role::GraphicsDocument)
        .and_then(|(_, node)| node.label())
        .expect("GraphicsDocument node must exist");
    assert!(
        plot_doc.contains("Delta = tau squared / 4"),
        "Plot landmark should verbalize TeX title, got: {plot_doc}"
    );
    assert!(!plot_doc.contains('\\') && !plot_doc.contains('^'));
}

#[test]
fn test_matrix_environments_and_unified_commands_render_in_egui_plot() {
    let font = test_font();
    for env in ["pmatrix", "bmatrix", "vmatrix", "Bmatrix"] {
        let input = format!(r"\begin{{{env}}} a & b \\ c & d \end{{{env}}}");
        let parsed = parse_latex_to_box(&input, &font, Color32::WHITE).unwrap();
        assert!(
            matches!(parsed, MathBox::Delimited { .. }),
            "Expected delimited matrix for {env}, got {parsed:?}"
        );
    }

    let job = parse_latex_with_font(
        r"\oint f + A^\dagger + P \iff Q + \Var(X) + \Cov(X, Y) + \tr(M) + \sqrt[3]{x}",
        font,
        Color32::WHITE,
    );
    assert!(job.text.contains('∮'));
    assert!(job.text.contains('†'));
    assert!(job.text.contains('⇔'));
    assert!(job.text.contains("Var"));
    assert!(job.text.contains("Cov"));
    assert!(job.text.contains("tr"));
    assert!(!job.text.contains('\\'));
}

#[test]
fn test_overset_binom_label_displaystyle_and_paper_symbols_lower_cleanly() {
    let font = test_font();
    let overset = parse_latex_to_box(r"\overset{d}{=}", &font, Color32::WHITE).unwrap();
    assert!(matches!(overset, MathBox::Aligned(ref rows) if rows.len() == 2));

    let binom = parse_latex_to_box(r"\binom{n}{k}", &font, Color32::WHITE).unwrap();
    assert!(matches!(
        binom,
        MathBox::Delimited {
            open: MathDelimiter::ParenOpen,
            close: MathDelimiter::ParenClose,
            ..
        }
    ));

    let job = parse_latex_with_font(
        r"\displaystyle A \setminus B \doteq \emptyset \parallel p \nmid q \gg 1 \angle \theta \rightleftharpoons x \label{eq:test}",
        font,
        Color32::WHITE,
    );
    for expected in ['∖', '≐', '∅', '∥', '∤', '≫', '∠', '⇌'] {
        assert!(
            job.text.contains(expected),
            "Missing symbol '{expected}' in rendered job: {}",
            job.text
        );
    }
    assert!(
        !job.text.contains('\\') && !job.text.contains("eq:test"),
        "Leaked command or label in rendered job: {}",
        job.text
    );
}
