use super::*;
use crate::fit::fit_model_with_axes;
#[cfg(not(target_arch = "wasm32"))]
use std::process::Command;

#[test]
fn test_fit_badge_overlay_copy_and_save_actions_emit_live_region() {
    let pts = vec![[1.0, 2.0], [2.0, 5.0], [3.0, 10.0], [4.0, 17.0]];
    let fit = fit_model_with_axes(
        &pts,
        FitType::Quadratic,
        "Sensor Curve",
        false,
        false,
        false,
    )
    .expect("fit");
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(800.0, 400.0),
    ));
    let mut toast = None;
    let out = ctx.run(
        egui::RawInput {
            screen_rect,
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                render_fit_overlay_actions(ui, &fit, &mut toast);
            });
        },
    );
    let ak = out.platform_output.accesskit_update.as_ref().unwrap();
    let rust_pos = ak
        .nodes
        .iter()
        .find_map(|(_, n)| {
            (n.role() == egui::accesskit::Role::Button && n.label() == Some("Copy Fit Rust"))
                .then(|| n.bounds().unwrap())
        })
        .map(|b| egui::pos2(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32))
        .expect("Copy Fit Rust button");

    for pressed in [true, false] {
        let _ = ctx.run(
            egui::RawInput {
                screen_rect,
                events: vec![
                    egui::Event::PointerMoved(rust_pos),
                    egui::Event::PointerButton {
                        pos: rust_pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    render_fit_overlay_actions(ui, &fit, &mut toast);
                });
            },
        );
    }
    assert_eq!(
        toast.as_ref().map(|(m, err)| (m.as_str(), *err)),
        Some(("Copied Rust fit evaluator to clipboard.", false))
    );
    assert!(
        ctx.data(|d| d.get_temp::<String>(egui::Id::new("aria_live_message")))
            .is_some()
    );
}

#[test]
fn test_fit_export_rejects_empty_or_nonfinite_coefficients() {
    let mut bad = FitResult {
        fit_type: FitType::Linear,
        coefficients: vec![1.0, f64::NAN],
        r_squared: 0.99,
        rmse: 0.0,
        residuals: crate::SharedPoints::default(),
        degree: 1,
        formula: "y = x".to_string(),
        dataset_name: "Bad".to_string(),
        log_x: false,
        log_y: false,
        log_mode: false,
        custom_evaluator: None,
        curve_fit: None,
    };
    assert!(!bad.has_finite_coefficients());
    assert!(bad.to_latex().is_err());
    assert!(bad.to_rust_fn().is_err());
    assert!(bad.to_python_fn().is_err());

    bad.coefficients.clear();
    assert!(bad.to_latex().is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_fit_export_linear_semilog_and_loglog_parity_and_rustc_2024() {
    let pts = vec![
        [1.0, 2.5],
        [2.0, 7.8],
        [5.0, 38.4],
        [10.0, 145.2],
        [20.0, 560.9],
    ];
    let sample_xs = [0.5_f64, 1.0, 3.5, 12.0, 25.0];
    let mut fits = Vec::new();

    for (deg, log_x, log_y) in [
        (2, false, false),
        (2, true, false),
        (1, false, true),
        (2, true, true),
    ] {
        let fit_type = if deg == 1 {
            FitType::Linear
        } else {
            FitType::Quadratic
        };
        let fit = fit_model_with_axes(&pts, fit_type, "Sensor Series", log_x, log_y, false)
            .expect("fit must succeed");
        let latex = fit.to_latex().expect("latex export");
        assert!(latex.contains(r"\begin{aligned}") && latex.contains("R^2 &="));
        if log_x {
            assert!(latex.contains(r"\log_{10}"));
        }
        if log_y {
            assert!(latex.contains("10^{"));
        }
        fits.push((fit, sample_xs.as_slice()));
    }
    verify_fit_batch_rust_parity(&fits);
    verify_fit_batch_python_parity(&fits);
}

#[cfg(not(target_arch = "wasm32"))]
fn compile_standalone_fit_rs(rustc: &std::ffi::OsStr, dir: &std::path::Path, fit: &FitResult) {
    let src_path = dir.join("fit_model.rs");
    let exe_ext = std::env::consts::EXE_SUFFIX;
    let standalone_bin = dir.join(format!("standalone_bin{exe_ext}"));
    let rs_src = fit.to_rust_fn().expect("rust fit source");
    std::fs::write(&src_path, &rs_src).expect("write fit_model.rs");
    let bin_check = Command::new(rustc)
        .args(["--edition", "2024", "-D", "warnings"])
        .arg(&src_path)
        .arg("-o")
        .arg(&standalone_bin)
        .output()
        .expect("rustc standalone");
    assert!(
        bin_check.status.success(),
        "standalone fit .rs must compile on Rust 2024:\n{}",
        String::from_utf8_lossy(&bin_check.stderr)
    );
    assert!(
        Command::new(&standalone_bin)
            .output()
            .unwrap()
            .status
            .success()
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_fit_batch_rust_parity(cases: &[(FitResult, &[f64])]) {
    static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let run_id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("fit_export_rs_{}_{run_id}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    compile_standalone_fit_rs(&rustc, &dir, &cases[0].0);

    let mut mods = String::new();
    let mut checks = String::from("fn main() {\n");
    for (idx, (fit, sample_xs)) in cases.iter().enumerate() {
        let rs_src = fit.to_rust_fn().expect("rust fit source");
        let mod_src = rs_src.replacen("\nfn main()", "\npub fn run_main()", 1);
        mods.push_str(&format!("mod fit_{idx} {{\n{mod_src}\n}}\n"));
        checks.push_str(&format!("    fit_{idx}::run_main();\n"));
        for &x in *sample_xs {
            let expected = fit.eval(x);
            checks.push_str(&format!(
                "    let v = fit_{idx}::fit_eval({x:?}_f64);\n\
                 \x20   assert!(((v - {expected:?}_f64).abs() / {expected:?}_f64.abs().max(1.0)) < 1e-9, \"Rust fit mismatch: {{v}} vs {expected:?}\");\n"
            ));
        }
    }
    checks.push_str("}\n");
    let harness_path = dir.join("harness.rs");
    let bin_path = dir.join(format!("harness_bin{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&harness_path, format!("{mods}\n{checks}")).expect("write harness");
    let h_out = Command::new(&rustc)
        .args(["--edition", "2024", "-D", "warnings"])
        .arg(&harness_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("compile harness");
    assert!(
        h_out.status.success(),
        "fit harness failed:\n{}",
        String::from_utf8_lossy(&h_out.stderr)
    );
    assert!(Command::new(&bin_path).output().unwrap().status.success());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(not(target_arch = "wasm32"))]
fn verify_fit_batch_python_parity(cases: &[(FitResult, &[f64])]) {
    let Some(py_cmd) = ["python3", "python"].into_iter().find(|cmd| {
        Command::new(cmd)
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .args(["-c", "import numpy"])
            .output()
            .is_ok_and(|o| o.status.success())
    }) else {
        return;
    };
    let mut script = String::new();
    for (fit, sample_xs) in cases {
        script.push_str(&fit.to_python_fn().expect("python fit source"));
        script.push('\n');
        for &x in *sample_xs {
            let expected = fit.eval(x);
            script.push_str(&format!(
                "assert abs(fit_eval({x:?}) - {expected:?}) / max(abs({expected:?}), 1.0) < 1e-9\n"
            ));
        }
    }
    let status = Command::new(py_cmd)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .args(["-c", &script])
        .status()
        .expect("python fit parity");
    assert!(status.success(), "Python fit_eval failed 1e-9 parity");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_nonlinear_fit_types_export_parity_and_rustc_2024() {
    let pos_pts = vec![
        [1.0, 2.2],
        [2.0, 4.9],
        [3.0, 9.8],
        [4.0, 17.5],
        [5.0, 28.0],
        [6.0, 39.2],
    ];
    let xs = [1.0_f64, 2.5, 4.5];
    let shifted_xs = [2020.0_f64, 2022.5, 2024.5];
    let mut fits = Vec::new();
    for ft in [
        FitType::Exponential,
        FitType::PowerLaw,
        FitType::Logarithmic,
        FitType::Logistic,
        FitType::Sinusoidal,
    ] {
        let fit = fit_model_with_axes(&pos_pts, ft, "Nonlinear", false, false, false)
            .expect("nonlinear fit");
        assert!(fit.to_latex().unwrap().contains("R^2 &="));
        fits.push((fit, xs.as_slice()));
    }

    let shifted_pts: Vec<[f64; 2]> = (0..6)
        .map(|i| {
            let x = 2020.0 + f64::from(i);
            [x, 3.5 * (0.4 * (x - 2020.0)).exp()]
        })
        .collect();
    let shifted_fit = fit_model_with_axes(
        &shifted_pts,
        FitType::Exponential,
        "ShiftedExp",
        false,
        false,
        false,
    )
    .expect("shifted exponential fit");
    assert!(shifted_fit.to_latex().unwrap().contains("2020"));
    fits.push((shifted_fit, shifted_xs.as_slice()));
    verify_fit_batch_rust_parity(&fits);
    verify_fit_batch_python_parity(&fits);
}
