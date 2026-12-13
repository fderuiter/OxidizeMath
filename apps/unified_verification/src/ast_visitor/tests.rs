use super::*;

fn ast_flags(code: &str) -> (bool, bool, bool) {
    let file = syn::parse_file(code).unwrap();
    let mut visitor = MaliciousCodeVisitor::default();
    visitor.visit_file(&file);
    (
        visitor.has_shell_execution,
        visitor.has_network_socket,
        visitor.has_suspicious_fs,
    )
}

#[test]
fn test_clone_detector_is_a_b_plus_c() {
    let code = "fn test() { let x = a * b + c; }";
    let file = syn::parse_file(code).unwrap();
    if let syn::Item::Fn(f) = &file.items[0]
        && let syn::Stmt::Local(l) = &f.block.stmts[0]
        && let Some(init) = &l.init
    {
        assert!(CloneDetectorVisitor::is_a_b_plus_c(&init.expr));
    }
}

#[test]
fn test_run_clone_detector_execution() {
    assert!(
        run_clone_detector(),
        "First-party code should pass clone detector"
    );
}

#[test]
fn test_prefilter_rejects_clean_and_unrelated_paths() {
    for snippet in [
        "fn add(a: i32, b: i32) -> i32 { a + b }",
        "fn benign(c: &mut std::process::Command) { let _ = std::process::Command::output(c); }",
        "fn net(s: &std::net::TcpStream, u: &std::net::UdpSocket) { let _ = (std::net::TcpStream::peer_addr(s), std::net::UdpSocket::local_addr(u)); }",
    ] {
        assert!(
            !may_contain_malicious_call(snippet),
            "unexpected match: {snippet}"
        );
        assert_eq!(ast_flags(snippet), (false, false, false));
    }
}

#[test]
fn test_prefilter_accepts_spaced_commented_raw_and_turbofish_calls() {
    for (snippet, expected) in [
        ("fn f() { Command :: new(\"ls\"); }", (true, false, false)),
        (
            "fn f() { TcpStream\n::\nconnect(\"a\"); }",
            (false, true, false),
        ),
        (
            "fn f() { UdpSocket\t::\tbind(\"b\"); }",
            (false, true, false),
        ),
        (
            "fn f() { std::fs::remove_dir_all(\"x\"); }",
            (false, false, true),
        ),
        (
            "fn f() { Command::/* c */new(\"sh\"); }",
            (true, false, false),
        ),
        (
            "fn f() { TcpStream::// c\nconnect(\"x\"); }",
            (false, true, false),
        ),
        (
            "fn f() { UdpSocket /* c */ ::bind(\"x\"); }",
            (false, true, false),
        ),
        ("fn f() { r#Command::new(\"sh\"); }", (true, false, false)),
        ("fn f() { Command::r#new(\"sh\"); }", (false, false, false)),
        ("fn f() { Command::<u8>::new(); }", (true, false, false)),
        (
            "fn f() { TcpStream::<u8>::connect(); }",
            (false, true, false),
        ),
        ("fn f() { UdpSocket::<u8>::bind(); }", (false, true, false)),
    ] {
        assert!(may_contain_malicious_call(snippet), "missed: {snippet}");
        assert_eq!(ast_flags(snippet), expected, "AST mismatch: {snippet}");
    }
}

#[test]
fn test_target_resolution_and_metadata_extraction() {
    let rustc_vv = "rustc 1.99.0\nhost: x86_64-unknown-linux-gnu\n";
    assert_eq!(
        resolve_target_triple(Some("wasm32-unknown-unknown"), Some(rustc_vv)),
        Some("wasm32-unknown-unknown".to_string())
    );
    assert_eq!(
        resolve_target_triple(Some("   "), Some(rustc_vv)),
        Some("x86_64-unknown-linux-gnu".to_string())
    );
    assert_eq!(resolve_target_triple(Some(""), None), None);

    let meta = serde_json::json!({
        "packages": [
            {"manifest_path": "/cache/serde-1.0/Cargo.toml", "source": "registry+https://github.com/rust-lang/crates.io-index"},
            {"manifest_path": "/app/crates/pure_math/Cargo.toml", "source": null}
        ]
    });
    assert_eq!(
        extract_crates_io_dep_paths(&meta),
        vec![PathBuf::from("/cache/serde-1.0")]
    );
}

#[test]
fn test_run_ast_visitor_execution() {
    assert!(run_ast_visitor());
}

#[test]
fn test_clone_detector_reports_spans_fn_names_hints_and_line_zero_fallback() {
    let src = concat!(
        "pub struct Grid { data: Vec<f64> }\n",
        "impl Grid {\n",
        "    pub fn sample_cell(&self, row: usize, width: usize, col: usize) -> f64 {\n",
        "        self.data[row * width + col]\n",
        "    }\n",
        "}\n",
        "pub fn to_rgb(x: f64, y: f64, z: f64) -> [u8; 3] {\n",
        "    [(x * 255.0) as u8, (y * 255.0) as u8, (z * 255.0) as u8]\n",
        "}\n",
    );
    let ast = syn::parse_file(src).expect("parse clone test file");
    let findings = detect_clones_in_ast(Path::new("crates/demo/src/grid.rs"), &ast);
    assert_eq!(
        findings.len(),
        2,
        "expected both index and color clones: {findings:?}"
    );
    assert!(findings[0].contains("crates/demo/src/grid.rs:4 (fn `sample_cell`)"));
    assert!(findings[0].contains("math_scalars::flatten_2d_index(x, y, width)"));
    assert!(findings[0].contains("math_scalars::mat_idx(row, col, ncols)"));
    assert!(findings[1].contains("crates/demo/src/grid.rs:7 (fn `to_rgb`)"));
    assert!(findings[1].contains("colormap"));

    // Macro-generated spans reporting line 0 must omit `:0`
    let line_zero_findings = format_clone_findings(
        "crates/demo/src/macro_gen.rs",
        &[(Some("macro_generated".to_string()), 0)],
        &[("macro_rgb".to_string(), 0)],
    );
    assert_eq!(line_zero_findings.len(), 2);
    assert!(
        line_zero_findings[0].contains("at crates/demo/src/macro_gen.rs (fn `macro_generated`)")
    );
    assert!(line_zero_findings[1].contains("at crates/demo/src/macro_gen.rs (fn `macro_rgb`)"));
    assert!(!line_zero_findings[0].contains(":0") && !line_zero_findings[1].contains(":0"));
}

const DUPLICATED_BUILD_CSR_A: &str = r#"
    fn build_csr(num_nodes: usize, edges: &[(usize, usize, f64)]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_nodes];
        for &(u, v, w) in edges {
            if u >= num_nodes || v >= num_nodes || u == v {
                continue;
            }
            adj[u].push((v, w));
            adj[v].push((u, w));
        }
        let mut row_ptr = Vec::with_capacity(num_nodes + 1);
        let mut col_idx = Vec::new();
        let mut weights = Vec::new();
        row_ptr.push(0);
        for nbrs in &mut adj {
            nbrs.sort_by_key(|&(col, _)| col);
            for &(col, w) in nbrs.iter() {
                col_idx.push(col);
                weights.push(w);
            }
            row_ptr.push(col_idx.len());
        }
        (row_ptr, col_idx, weights)
    }
"#;

const DUPLICATED_BUILD_CSR_B: &str = r#"
    fn build_csr(n: usize, edge_list: &[(usize, usize, f64)]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut buckets: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for &(a, b, weight) in edge_list {
            if a >= n || b >= n || a == b {
                continue;
            }
            buckets[a].push((b, weight));
            buckets[b].push((a, weight));
        }
        let mut offsets = Vec::with_capacity(n + 1);
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        offsets.push(0);
        for row in &mut buckets {
            row.sort_by_key(|&(target, _)| target);
            for &(target, val) in row.iter() {
                cols.push(target);
                vals.push(val);
            }
            offsets.push(cols.len());
        }
        (offsets, cols, vals)
    }
"#;

#[test]
fn test_cross_file_clone_detector_rejects_duplicated_build_csr_bodies() {
    let ast_a = syn::parse_file(DUPLICATED_BUILD_CSR_A).expect("parse src_a");
    let ast_b = syn::parse_file(DUPLICATED_BUILD_CSR_B).expect("parse src_b");
    let findings = cross_file_clones::detect_cross_file_function_clones(&[
        (
            Path::new("crates/03_domains/domain_physics/src/graph_ising.rs"),
            &ast_a,
        ),
        (
            Path::new("crates/03_domains/domain_applied/src/graph_replicator_system.rs"),
            &ast_b,
        ),
    ]);
    assert_eq!(
        findings.len(),
        1,
        "expected cross-file clone finding for duplicated build_csr: {findings:?}"
    );
    assert!(findings[0].contains("Cross-file normalized function clone"));
    assert!(findings[0].contains("build_csr"));

    let syn::Item::Fn(fn_a) = &ast_a.items[0] else {
        panic!("expected fn in ast_a");
    };
    let syn::Item::Fn(fn_b) = &ast_b.items[0] else {
        panic!("expected fn in ast_b");
    };
    let hash_a = CloneDetectorVisitor::normalized_body_hash(&fn_a.sig, &fn_a.block);
    let hash_b = CloneDetectorVisitor::normalized_body_hash(&fn_b.sig, &fn_b.block);
    assert!(hash_a.is_some());
    assert_eq!(
        hash_a, hash_b,
        "Type-2 clones with renamed locals must produce identical normalized body hashes"
    );
}

#[test]
fn test_clone_detector_flags_self_cols_and_self_width_2d_indexing() {
    let src = concat!(
        "pub struct Grid { data: Vec<f64>, cols: usize, width: usize }\n",
        "impl Grid {\n",
        "    pub fn at_cols(&self, row: usize, col: usize) -> f64 {\n",
        "        self.data[row * self.cols + col]\n",
        "    }\n",
        "    pub fn at_width(&self, y: usize, x: usize) -> f64 {\n",
        "        self.data[y * self.width + x]\n",
        "    }\n",
        "}\n",
    );
    let ast = syn::parse_file(src).expect("parse field-index clone test");
    let findings = detect_clones_in_ast(Path::new("crates/demo/src/field_grid.rs"), &ast);
    assert_eq!(
        findings.len(),
        2,
        "expected both self.cols and self.width indexing patterns to be flagged: {findings:?}"
    );
    assert!(findings[0].contains("fn `at_cols`"));
    assert!(findings[1].contains("fn `at_width`"));
}

#[test]
fn test_clone_detector_flags_swapped_flatten_2d_index_args_and_allows_valid_calls() {
    let src = concat!(
        "fn bad_xy(x: usize, y: usize, w: usize) -> usize {\n",
        "    math_scalars::flatten_2d_index(y, x, w)\n",
        "}\n",
        "fn bad_cast(x: i32, y: i32, w: usize) -> usize {\n",
        "    flatten_2d_index(y as usize, x as usize, w)\n",
        "}\n",
        "fn bad_row_col(row: usize, col: usize, w: usize) -> usize {\n",
        "    math_scalars::flatten_2d_index(row, col, w)\n",
        "}\n",
        "fn ok_xy(x: usize, y: usize, w: usize) -> usize {\n",
        "    math_scalars::flatten_2d_index(x, y, w)\n",
        "}\n",
        "fn ok_col_row(row: usize, col: usize, w: usize) -> usize {\n",
        "    flatten_2d_index(col, row, w)\n",
        "}\n",
        "fn ok_ji(i: usize, j: usize, cols: usize) -> usize {\n",
        "    math_scalars::flatten_2d_index(j, i, cols)\n",
        "}\n",
    );
    let ast = syn::parse_file(src).expect("parse swapped flatten_2d_index test");
    let findings = detect_clones_in_ast(Path::new("crates/demo/src/swapped.rs"), &ast);
    assert_eq!(
        findings.len(),
        3,
        "expected only the 3 inverted calls to be flagged: {findings:?}"
    );
    assert!(findings[0].contains("fn `bad_xy`") && findings[0].contains("flatten_2d_index(y, x,"));
    assert!(
        findings[1].contains("fn `bad_cast`") && findings[1].contains("flatten_2d_index(y, x,")
    );
    assert!(
        findings[2].contains("fn `bad_row_col`")
            && findings[2].contains("flatten_2d_index(row, col,")
    );
    assert!(findings[2].contains("math_scalars::mat_idx(row, col, ncols)"));
}

#[test]
fn test_index_guard_flags_swapped_mat_idx_aliases_and_struct_fields() {
    let src = concat!(
        "fn bad_mat(col: usize, row: usize, c: usize, r: usize, col_idx: i32, row_idx: i32, src_x: usize, src_y: usize, pt: Pt, ncols: usize) -> usize {\n",
        "    let _ = mat_idx(col, row, ncols);\n",
        "    let _ = math_scalars::mat_idx(c, r, ncols);\n",
        "    let _ = mat_idx(col_idx as usize, (row_idx as usize), ncols);\n",
        "    let _ = mat_idx(src_x, src_y, ncols);\n",
        "    let _ = mat_idx(pt.x, pt.y, ncols);\n",
        "    let _ = flatten_2d_index(r, c, ncols);\n",
        "    let _ = flatten_2d_index(row_idx, col_idx, ncols);\n",
        "    let _ = flatten_2d_index(src_y, src_x, ncols);\n",
        "    let _ = flatten_2d_index(pt.row, pt.col, ncols);\n",
        "    flatten_2d_index(pt.y, pt.x, ncols)\n",
        "}\n",
        "fn ok_calls(row: usize, col: usize, r: usize, c: usize, i: usize, j: usize, pt: Pt, ncols: usize) -> usize {\n",
        "    let _ = mat_idx(row, col, ncols);\n",
        "    let _ = mat_idx(r, c, ncols);\n",
        "    let _ = mat_idx(pt.y, pt.x, ncols);\n",
        "    let _ = mat_idx(i, j, ncols);\n",
        "    let _ = mat_idx(j, i, ncols);\n",
        "    flatten_2d_index(pt.x, pt.y, ncols)\n",
        "}\n",
    );
    let ast = syn::parse_file(src).expect("parse mat_idx and alias test");
    let findings = detect_clones_in_ast(Path::new("crates/demo/src/matrix.rs"), &ast);
    assert_eq!(
        findings.len(),
        10,
        "expected all 10 inverted calls to be flagged: {findings:?}"
    );
    assert!(findings[0].contains("`mat_idx(col, row, ...)`"));
    assert!(findings[0].contains("expects `(row, col)` (row first)"));
    assert!(findings[1].contains("`mat_idx(c, r, ...)`"));
    assert!(findings[2].contains("`mat_idx(col_idx, row_idx, ...)`"));
    assert!(findings[3].contains("`mat_idx(src_x, src_y, ...)`"));
    assert!(findings[4].contains("`mat_idx(pt.x, pt.y, ...)`"));
    assert!(findings[5].contains("`flatten_2d_index(r, c, ...)`"));
    assert!(findings[8].contains("`flatten_2d_index(pt.row, pt.col, ...)`"));
    assert!(findings[9].contains("`flatten_2d_index(pt.y, pt.x, ...)`"));
}

#[test]
fn test_index_guard_scans_types_rs_and_enforces_scoped_exemptions() {
    assert!(is_clone_detector_candidate(
        "crates/02_engines/engine_linalg/src/types.rs"
    ));
    assert!(!is_clone_detector_candidate(
        "crates/01_pure/math_commons/src/math_kernel/colormap.rs"
    ));

    let src = concat!(
        "fn transpose_grid(x: usize, y: usize, side: usize) -> usize {\n",
        "    flatten_2d_index(y, x, side)\n",
        "}\n",
        "fn dense_get(data: &[f64], r: usize, c: usize, ncols: usize) -> f64 {\n",
        "    let _ = data[r * ncols + c];\n",
        "    data[mat_idx(c, r, ncols)]\n",
        "}\n",
    );
    let ast = syn::parse_file(src).expect("parse types.rs and exemption test");
    let path = Path::new("crates/02_engines/engine_linalg/src/types.rs");

    // Without exemptions, transpose_grid is NO LONGER skipped by substring, and types.rs
    // flags swapped mat_idx while keeping manual clone patterns excluded on types.rs.
    let unexempt = detect_clones_in_ast(path, &ast);
    assert_eq!(unexempt.len(), 2, "expected 2 swap findings: {unexempt:?}");
    assert!(unexempt[0].contains("fn `transpose_grid`"));
    assert!(unexempt[1].contains("fn `dense_get`") && unexempt[1].contains("mat_idx(c, r,"));

    let exemptions = vec![crate::whitelist::IndexGuardExemption {
        file: "crates/02_engines/engine_linalg/src/types.rs".to_string(),
        function: "transpose_grid".to_string(),
        reason: "Intentional in-place transpose".to_string(),
    }];
    let scoped = detect_clones_in_ast_with_exemptions(path, &ast, &exemptions);
    assert_eq!(
        scoped.len(),
        1,
        "only dense_get should remain flagged: {scoped:?}"
    );
    assert!(scoped[0].contains("fn `dense_get`"));

    let wrong_file = detect_clones_in_ast_with_exemptions(
        Path::new("crates/02_engines/engine_linalg/src/other.rs"),
        &ast,
        &exemptions,
    );
    assert!(wrong_file.iter().any(|f| f.contains("fn `transpose_grid`")));
}
