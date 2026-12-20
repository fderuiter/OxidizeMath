use crate::{
    LatexParseError, MathAccent, MathDelimiter, MathEnvKind, MathNode, MathSpace, MathStyle,
    ParseBudget, SymbolCategory, accent_kind_from_cmd, is_upright_function, lookup_symbol,
    map_blackboard_bold, parse_latex, parse_latex_with_budget, resolve_text_escapes,
};

#[test]
fn test_budgets_and_error_bounds() {
    assert_eq!(ParseBudget::UI.max_bytes, 2_048);
    assert_eq!(ParseBudget::UI.max_depth, 16);
    assert_eq!(ParseBudget::UI.max_nodes, 256);
    assert_eq!(ParseBudget::PAPER.max_bytes, 8_192);
    assert_eq!(ParseBudget::PAPER.max_depth, 24);
    assert_eq!(ParseBudget::PAPER.max_nodes, 1_024);

    let too_long = "x".repeat(ParseBudget::UI.max_bytes + 1);
    assert_eq!(parse_latex(&too_long), Err(LatexParseError::InputTooLong));
    assert!(parse_latex_with_budget(&too_long, ParseBudget::PAPER).is_ok());

    let deep_ui = format!("{}x{}", "{".repeat(17), "}".repeat(17));
    assert_eq!(
        parse_latex(&deep_ui),
        Err(LatexParseError::DepthLimitExceeded)
    );
    assert!(parse_latex_with_budget(&deep_ui, ParseBudget::PAPER).is_ok());

    let too_many_nodes = "+".repeat(ParseBudget::UI.max_nodes + 1);
    assert_eq!(
        parse_latex(&too_many_nodes),
        Err(LatexParseError::NodeBudgetExceeded)
    );

    assert_eq!(
        parse_latex(r"\frac{a}{b"),
        Err(LatexParseError::SyntaxError)
    );
    assert_eq!(parse_latex("a + b}"), Err(LatexParseError::SyntaxError));
}

#[test]
fn test_fractions_roots_scripts_and_pmod() {
    let frac = parse_latex(r"\frac{a}{b}").unwrap();
    assert_eq!(
        frac,
        MathNode::Fraction {
            numerator: Box::new(MathNode::Ident("a".into())),
            denominator: Box::new(MathNode::Ident("b".into())),
        }
    );

    let cbrt = parse_latex(r"\sqrt[3]{x}").unwrap();
    assert_eq!(
        cbrt,
        MathNode::Root {
            index: Some(Box::new(MathNode::Number("3".into()))),
            radicand: Box::new(MathNode::Ident("x".into())),
        }
    );

    let script = parse_latex(r"x_i^2").unwrap();
    assert!(matches!(
        script,
        MathNode::Script {
            base: Some(_),
            sup: Some(_),
            sub: Some(_)
        }
    ));

    let pmod = parse_latex(r"a \equiv b \pmod{p}").unwrap();
    assert!(
        matches!(pmod, MathNode::Row(ref items) if items.iter().any(|n| matches!(n, MathNode::Pmod(_))))
    );
}

#[test]
fn test_all_nine_environments() {
    let envs = [
        ("aligned", MathEnvKind::Aligned),
        ("align", MathEnvKind::Align),
        ("align*", MathEnvKind::AlignStar),
        ("gathered", MathEnvKind::Gathered),
        ("cases", MathEnvKind::Cases),
        ("pmatrix", MathEnvKind::PMatrix),
        ("bmatrix", MathEnvKind::BMatrix),
        ("vmatrix", MathEnvKind::VMatrix),
        ("Bmatrix", MathEnvKind::CurlyBMatrix),
    ];

    for (name, expected_kind) in envs {
        let input = format!(r"\begin{{{name}}} a & b \\ c & d \end{{{name}}}");
        let parsed = parse_latex(&input).unwrap();
        match parsed {
            MathNode::Environment { kind, rows } => {
                assert_eq!(kind, expected_kind);
                assert_eq!(rows.len(), 2);
                assert_eq!(rows[0].len(), 2);
                assert_eq!(rows[1].len(), 2);
            }
            other => panic!("Expected Environment for {name}, got {other:?}"),
        }
    }
}

#[test]
fn test_unified_symbols_accents_styles_and_delimiters() {
    for cmd in [
        "alpha", "omega", "Gamma", "Omega", "infty", "hbar", "ell", "AA", "deg",
    ] {
        let entry = lookup_symbol(cmd).unwrap_or_else(|| panic!("missing ident {cmd}"));
        assert_eq!(entry.category, SymbolCategory::Identifier);
    }

    for cmd in [
        "sum",
        "prod",
        "int",
        "iint",
        "oint",
        "odot",
        "ddots",
        "vdots",
        "top",
        "bot",
        "wedge",
        "vee",
        "dagger",
        "iff",
        "Leftrightarrow",
        "implies",
        "mapsto",
    ] {
        let entry = lookup_symbol(cmd).unwrap_or_else(|| panic!("missing operator {cmd}"));
        assert_eq!(entry.category, SymbolCategory::Operator);
    }

    for cmd in [
        "mid", "lfloor", "rfloor", "lceil", "rceil", "langle", "rangle", "Vert",
    ] {
        let entry = lookup_symbol(cmd).unwrap_or_else(|| panic!("missing delimiter {cmd}"));
        assert_eq!(entry.category, SymbolCategory::Delimiter);
    }

    for cmd in [
        "sin", "cosh", "sinh", "arcsin", "arccos", "arctan", "tr", "Var", "Cov", "Pr",
    ] {
        assert!(is_upright_function(cmd), "missing upright function {cmd}");
    }

    assert_eq!(accent_kind_from_cmd("widehat"), Some(MathAccent::Hat));
    assert_eq!(accent_kind_from_cmd("widetilde"), Some(MathAccent::Tilde));
    assert_eq!(map_blackboard_bold("RZNQC"), "ℝℤℕℚℂ");
    assert_eq!(resolve_text_escapes(r"5.43 \AA 90\deg"), "5.43 Å 90°");
}

#[test]
fn test_styles_delimiters_negation_and_linebreaks() {
    let styled = parse_latex(r"\mathbb{R} + \mathsf{S} + \mathit{v}").unwrap();
    let MathNode::Row(items) = styled else {
        panic!("expected row");
    };
    assert!(items.iter().any(|n| matches!(
        n,
        MathNode::Styled {
            style: MathStyle::Blackboard,
            ..
        }
    )));
    assert!(items.iter().any(|n| matches!(
        n,
        MathNode::Styled {
            style: MathStyle::SansSerif,
            ..
        }
    )));
    assert!(items.iter().any(|n| matches!(
        n,
        MathNode::Styled {
            style: MathStyle::Italic,
            ..
        }
    )));

    let delim = parse_latex(r"\left\lfloor \frac{x}{2} \right\rfloor").unwrap();
    assert!(matches!(
        delim,
        MathNode::Delimited {
            open: MathDelimiter::FloorOpen,
            close: MathDelimiter::FloorClose,
            ..
        }
    ));

    let neg = parse_latex(r"a \not\equiv b").unwrap();
    assert!(
        matches!(neg, MathNode::Row(ref v) if v.iter().any(|n| matches!(n, MathNode::Symbol { text, .. } if text == "≢")))
    );

    let lb = parse_latex(r"a \\ b").unwrap();
    assert!(
        matches!(lb, MathNode::Row(ref v) if v.contains(&MathNode::Space(MathSpace::LineBreak)))
    );
}

#[test]
fn test_paper_symbols_label_displaystyle_overset_and_binom() {
    for (cmd, expected_glyph, expected_cat) in [
        ("nmid", "∤", SymbolCategory::Operator),
        ("parallel", "∥", SymbolCategory::Operator),
        ("rightleftharpoons", "⇌", SymbolCategory::Operator),
        ("emptyset", "∅", SymbolCategory::Identifier),
        ("gg", "≫", SymbolCategory::Operator),
        ("setminus", "∖", SymbolCategory::Operator),
        ("doteq", "≐", SymbolCategory::Operator),
        ("angle", "∠", SymbolCategory::Operator),
    ] {
        let entry = lookup_symbol(cmd).unwrap_or_else(|| panic!("missing symbol {cmd}"));
        assert_eq!(entry.unicode, expected_glyph, "wrong glyph for {cmd}");
        assert_eq!(entry.category, expected_cat, "wrong category for {cmd}");
    }

    let labeled = parse_latex(r"x = 1 \label{eq:one}").unwrap();
    let plain = parse_latex(r"x = 1 ").unwrap();
    assert_eq!(labeled, plain);

    let display = parse_latex(r"\displaystyle \int_0^1 x \, dx").unwrap();
    assert!(
        !format!("{display:?}").contains("UnknownCommand"),
        "displaystyle should be a no-op directive, got {display:?}"
    );

    let overset = parse_latex(r"\overset{d}{=}").unwrap();
    assert_eq!(
        overset,
        MathNode::Overset {
            over: Box::new(MathNode::Ident("d".into())),
            base: Box::new(MathNode::Operator("=".into())),
        }
    );

    let binom = parse_latex(r"\binom{n}{k}").unwrap();
    assert_eq!(
        binom,
        MathNode::Binom {
            top: Box::new(MathNode::Ident("n".into())),
            bottom: Box::new(MathNode::Ident("k".into())),
        }
    );
}
