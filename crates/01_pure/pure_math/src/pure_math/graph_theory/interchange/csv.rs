//! Deterministic weighted edge-list `.csv` parser and serializer.

use super::{GraphTheoryError, InterchangeGraph, InterchangeNode, TokenResolver, format_f64};

/// Serializes `graph` into a deterministic `source,target,weight` `.csv` table.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::interchange::{
///     InterchangeGraph, parse_edge_csv, to_edge_csv,
/// };
///
/// let mut g = InterchangeGraph::new(false);
/// g.push_edge(0, 1, 1.5)?;
/// g.push_edge(1, 2, 3.25)?;
/// let csv = to_edge_csv(&g)?;
/// let round_trip = parse_edge_csv(&csv)?;
/// assert_eq!(round_trip.edges.len(), 2);
/// assert!((round_trip.edges[1].weight - 3.25).abs() < 1e-9);
/// # Ok::<(), math_explorer::error::Error>(())
/// ```
#[verified_engine::verified(alloc_ok = "formatter")]
pub fn to_edge_csv(graph: &InterchangeGraph) -> Result<String, GraphTheoryError> {
    graph.validate()?;
    let mut out = String::new();
    if graph.directed {
        out.push_str("# directed=true\n");
    }
    for (&id, node) in &graph.nodes {
        let (xs, ys) = match node.pos {
            Some((x, y)) => (format_f64(x), format_f64(y)),
            None => (String::new(), String::new()),
        };
        if let Some(lbl) = &node.label {
            out.push_str(&format!(
                "# node,{id},{xs},{ys},{}\n",
                oxidize_core::export::escape_csv_field(lbl)
            ));
        } else {
            out.push_str(&format!("# node,{id},{xs},{ys}\n"));
        }
    }
    out.push_str("source,target,weight\n");
    for edge in &graph.edges {
        out.push_str(&format!(
            "{},{},{}\n",
            edge.source,
            edge.target,
            format_f64(edge.weight)
        ));
    }
    Ok(out)
}

#[verified_engine::verified(alloc_ok = "formatter")]
fn unescape_csv_field(raw: &str) -> String {
    let trimmed = raw.trim();
    let inner = if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        &trimmed[1..(trimmed.len() - 1)]
    } else {
        trimmed
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' && chars.peek() == Some(&'"') {
            chars.next();
            out.push('"');
        } else if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn split_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut prev_bs = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes && ch == '"' && !prev_bs {
            if chars.peek() == Some(&'"') {
                cur.push('"');
                cur.push(chars.next().unwrap_or('"'));
            } else {
                in_quotes = false;
                cur.push(ch);
            }
            prev_bs = false;
        } else if !in_quotes && ch == '"' {
            in_quotes = true;
            cur.push(ch);
            prev_bs = false;
        } else if in_quotes {
            prev_bs = ch == '\\' && !prev_bs;
            cur.push(ch);
        } else if ch == ',' {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur);
    fields
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn split_csv_records(input: &str) -> Vec<String> {
    let mut records = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut prev_bs = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' && !prev_bs {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    cur.push(chars.next().unwrap_or('"'));
                } else {
                    in_quotes = false;
                    cur.push(ch);
                }
                prev_bs = false;
            } else {
                prev_bs = ch == '\\' && !prev_bs;
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
            cur.push(ch);
            prev_bs = false;
        } else if ch == '\n' {
            if cur.ends_with('\r') {
                cur.pop();
            }
            records.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        if cur.ends_with('\r') {
            cur.pop();
        }
        records.push(cur);
    }
    records
}

/// Parses a `source,target[,weight]` `.csv` edge list into a validated [`InterchangeGraph`].
#[verified_engine::verified]
pub fn parse_edge_csv(input: &str) -> Result<InterchangeGraph, GraphTheoryError> {
    let mut graph = InterchangeGraph::new(false);
    let mut resolver = TokenResolver::default();
    let records = split_csv_records(input);
    resolver.observe_all(collect_csv_tokens(&records));
    let mut saw_data_row = false;

    for (line_idx, raw_line) in records.iter().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            apply_csv_metadata_comment(comment.trim(), &mut graph, &mut resolver)?;
            continue;
        }
        if !saw_data_row && is_csv_header(line) {
            saw_data_row = true;
            continue;
        }
        saw_data_row = true;
        parse_csv_edge_row(line_idx + 1, line, &mut graph, &mut resolver)?;
    }
    graph.validate()?;
    Ok(graph)
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn collect_csv_tokens(records: &[String]) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut saw_data_row = false;
    for raw_line in records {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            let cols = split_csv_fields(comment.trim());
            if cols.len() >= 2 && cols[0].trim().eq_ignore_ascii_case("node") {
                tokens.push(unescape_csv_field(&cols[1]));
            }
            continue;
        }
        if !saw_data_row && is_csv_header(line) {
            saw_data_row = true;
            continue;
        }
        saw_data_row = true;
        let cols = split_csv_fields(line);
        if cols.len() >= 2 {
            tokens.push(unescape_csv_field(&cols[0]));
            tokens.push(unescape_csv_field(&cols[1]));
        }
    }
    tokens
}

#[verified_engine::verified]
fn apply_csv_metadata_comment(
    comment: &str,
    graph: &mut InterchangeGraph,
    resolver: &mut TokenResolver,
) -> Result<(), GraphTheoryError> {
    if comment.eq_ignore_ascii_case("directed=true") {
        graph.directed = true;
        return Ok(());
    }
    let cols = split_csv_fields(comment);
    if cols.len() < 2 || !cols[0].trim().eq_ignore_ascii_case("node") {
        return Ok(());
    }
    let id_token = unescape_csv_field(&cols[1]);
    let (id, sym_label) = resolver.resolve(&id_token);
    let pos = if cols.len() >= 4 && (!cols[2].trim().is_empty() || !cols[3].trim().is_empty()) {
        let x = cols[2]
            .trim()
            .parse::<f64>()
            .map_err(|_| GraphTheoryError::ParseError {
                format: "CSV",
                message: format!("invalid node x coordinate '{}'", cols[2].trim()),
            })?;
        let y = cols[3]
            .trim()
            .parse::<f64>()
            .map_err(|_| GraphTheoryError::ParseError {
                format: "CSV",
                message: format!("invalid node y coordinate '{}'", cols[3].trim()),
            })?;
        Some((x, y))
    } else {
        None
    };
    let label = if cols.len() >= 5 && !cols[4].trim().is_empty() {
        Some(unescape_csv_field(&cols[4]))
    } else {
        sym_label
    };
    graph.insert_node(InterchangeNode { id, pos, label })
}

#[verified_engine::verified]
fn is_csv_header(line: &str) -> bool {
    let cols = split_csv_fields(line);
    if cols.len() < 2 {
        return false;
    }
    let c0 = cols[0].trim();
    let c1 = cols[1].trim();
    let is_src = c0.eq_ignore_ascii_case("source")
        || c0.eq_ignore_ascii_case("src")
        || c0.eq_ignore_ascii_case("u")
        || c0.eq_ignore_ascii_case("from");
    let is_dst = c1.eq_ignore_ascii_case("target")
        || c1.eq_ignore_ascii_case("dst")
        || c1.eq_ignore_ascii_case("v")
        || c1.eq_ignore_ascii_case("to");
    if cols.len() >= 3 && !cols[2].trim().is_empty() {
        let c2 = cols[2].trim();
        let is_weight_kw = c2.eq_ignore_ascii_case("weight")
            || c2.eq_ignore_ascii_case("w")
            || c2.eq_ignore_ascii_case("cost")
            || c2.eq_ignore_ascii_case("capacity")
            || c2.eq_ignore_ascii_case("value");
        return is_src && is_dst && is_weight_kw;
    }
    (c0.eq_ignore_ascii_case("source") && c1.eq_ignore_ascii_case("target"))
        || (c0.eq_ignore_ascii_case("from") && c1.eq_ignore_ascii_case("to"))
}

#[verified_engine::verified]
fn parse_csv_edge_row(
    line_num: usize,
    line: &str,
    graph: &mut InterchangeGraph,
    resolver: &mut TokenResolver,
) -> Result<(), GraphTheoryError> {
    let cols = split_csv_fields(line);
    if cols.len() < 2 || cols.len() > 4 || cols[0].trim().is_empty() || cols[1].trim().is_empty() {
        return Err(GraphTheoryError::ParseError {
            format: "CSV",
            message: format!("line {line_num}: expected 'source,target[,weight]'"),
        });
    }
    let u_tok = unescape_csv_field(&cols[0]);
    let v_tok = unescape_csv_field(&cols[1]);
    let (u, u_lbl) = resolver.resolve(&u_tok);
    let (v, v_lbl) = resolver.resolve(&v_tok);
    let weight = if cols.len() >= 3 && !cols[2].trim().is_empty() {
        let w = cols[2]
            .trim()
            .parse::<f64>()
            .map_err(|_| GraphTheoryError::ParseError {
                format: "CSV",
                message: format!("line {line_num}: invalid weight '{}'", cols[2].trim()),
            })?;
        if !w.is_finite() {
            return Err(GraphTheoryError::InvalidWeight { value: w });
        }
        w
    } else {
        1.0
    };
    graph.ensure_node_with_label(u, u_lbl)?;
    graph.ensure_node_with_label(v, v_lbl)?;
    graph.push_edge(u, v, weight)
}

// [cite:graph_parameters_rust]
