use super::concurrency_eval::{
    EvalContext, ExprRefs, PushSimContext, SimEvent, Token, eval_tokens, next_closed_gha_expr,
    parse_ident_or_context, tokenize_expr,
};
use super::expressions::skip_single_quoted;
use serde_json::Value;

fn check_all_gha_exprs_closed(mut s: &str) -> Result<(), ()> {
    while let Some((_, _, rest)) = next_closed_gha_expr(s)? {
        s = rest;
    }
    Ok(())
}

fn scan_fallback_refs(expr: &str) -> ExprRefs {
    let bytes = expr.as_bytes();
    let (mut idx, mut refs) = (0, ExprRefs::default());
    while idx < bytes.len() {
        if bytes[idx] == b'\'' {
            idx = skip_single_quoted(bytes, idx);
        } else if let Ok((Token::Context(segs), next)) = parse_ident_or_context(expr, idx) {
            refs.record_context_path(&segs);
            idx = next;
        } else {
            idx += 1;
        }
    }
    refs
}

pub(super) fn analyze_and_render_template(
    raw: &str,
    ctx: Option<&dyn EvalContext>,
) -> Result<(String, ExprRefs), ()> {
    let (mut remaining, mut out, mut total_refs) = (raw, String::new(), ExprRefs::default());
    while let Some((prefix, expr, rest)) = next_closed_gha_expr(remaining)? {
        out.push_str(prefix);
        if let Ok((tokens, refs)) = tokenize_expr(expr) {
            total_refs.merge(refs);
            if let Some(sim_ctx) = ctx {
                out.push_str(&eval_tokens(&tokens, sim_ctx)?.as_gha_str());
            }
        } else if ctx.is_some() {
            return Err(());
        } else {
            total_refs.merge(scan_fallback_refs(expr));
        }
        remaining = rest;
    }
    out.push_str(remaining);
    Ok((out, total_refs))
}

pub(super) fn eval_condition(raw: &str, ctx: &PushSimContext<'_>) -> Result<bool, ()> {
    let trimmed = raw.trim();
    if let Some((prefix, expr, rest)) = next_closed_gha_expr(trimmed)? {
        if prefix.is_empty() && rest.is_empty() {
            let (tokens, _) = tokenize_expr(expr)?;
            return Ok(eval_tokens(&tokens, ctx)?.is_truthy());
        }
        let (rendered, _) = analyze_and_render_template(trimmed, Some(ctx))?;
        return match rendered.trim().to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" | "" => Ok(false),
            _ => Err(()),
        };
    }
    let (tokens, _) = tokenize_expr(trimmed)?;
    Ok(eval_tokens(&tokens, ctx)?.is_truthy())
}

fn extract_push_list(yaml: &Value, key: &str) -> Result<Vec<String>, String> {
    let Some(Value::Object(on_map)) = yaml.get("on") else {
        return Ok(Vec::new());
    };
    let Some(Value::Object(push_map)) = on_map.get("push") else {
        return Ok(Vec::new());
    };
    let Some(list_val) = push_map.get(key) else {
        return Ok(Vec::new());
    };
    match list_val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(format!(
                    "Workflow 'on.push.{key}' cannot contain an empty pattern."
                ));
            }
            Ok((!trimmed.starts_with('!'))
                .then(|| trimmed.to_string())
                .into_iter()
                .collect())
        }
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                    return Err(format!(
                        "Workflow 'on.push.{key}' entries must be non-empty strings."
                    ));
                };
                if !s.starts_with('!') {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err(format!(
            "Workflow 'on.push.{key}' must be a string or sequence of strings."
        )),
    }
}

fn has_trigger(yaml: &Value, event_name: &str) -> bool {
    match yaml.get("on") {
        Some(Value::String(s)) => s.trim() == event_name,
        Some(Value::Array(items)) => items
            .iter()
            .any(|v| v.as_str().map(str::trim) == Some(event_name)),
        Some(Value::Object(map)) => map.contains_key(event_name),
        _ => false,
    }
}

fn sample_branches(pattern: &str) -> Vec<String> {
    if pattern.contains('*') || pattern.contains('?') {
        ["a", "b"]
            .into_iter()
            .map(|tag| {
                pattern
                    .replace("**", &format!("nested/branch-{tag}"))
                    .replace('*', &format!("canary-{tag}"))
                    .replace('?', tag)
            })
            .collect()
    } else {
        vec![pattern.to_string()]
    }
}

fn sample_tag(pattern: &str) -> String {
    pattern
        .replace("**", "1.0.0")
        .replace('*', "1.0.0")
        .replace('?', "0")
}

fn has_deploy_permissions(perms: &Value) -> bool {
    match perms {
        Value::String(s) => s == "write-all",
        Value::Object(map) => ["pages", "contents", "id-token"]
            .iter()
            .any(|scope| map.get(*scope).and_then(Value::as_str) == Some("write")),
        _ => false,
    }
}

fn is_deploy_capable_job(job_map: &serde_json::Map<String, Value>) -> bool {
    if job_map.contains_key("environment") {
        return true;
    }
    if job_map
        .get("permissions")
        .is_some_and(has_deploy_permissions)
    {
        return true;
    }
    job_map
        .get("uses")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|u| {
            u == "./.github/workflows/ci-pages.yml" || u == "./.github/workflows/ci-release.yml"
        })
}

fn is_deploy_capable_workflow(yaml: &Value) -> bool {
    if yaml.get("permissions").is_some_and(has_deploy_permissions) {
        return true;
    }
    yaml.get("jobs")
        .and_then(Value::as_object)
        .is_some_and(|jobs| {
            jobs.values()
                .any(|v| v.as_object().is_some_and(is_deploy_capable_job))
        })
}

fn validate_cancel_type(cancel_val: &Value, owner: &str) -> Result<(), String> {
    match cancel_val {
        Value::Bool(_) => Ok(()),
        Value::String(s) if !s.trim().is_empty() => check_all_gha_exprs_closed(s).map_err(|()| {
            format!(
                "{owner} 'concurrency' cancel-in-progress contains an unclosed '${{{{' expression."
            )
        }),
        _ => Err(format!(
            "{owner} 'concurrency' cancel-in-progress must be a boolean or non-empty expression string."
        )),
    }
}

fn parse_concurrency_mapping<'a>(
    map: &'a serde_json::Map<String, Value>,
    owner: &str,
) -> Result<(&'a str, Option<&'a Value>), String> {
    for key in map.keys() {
        if key != "group" && key != "cancel-in-progress" {
            return Err(format!(
                "{owner} 'concurrency' block contains unknown key '{key}'."
            ));
        }
    }
    let group_val = map
        .get("group")
        .ok_or_else(|| format!("{owner} 'concurrency' block must specify a 'group'."))?;
    let Value::String(group) = group_val else {
        return Err(format!("{owner} 'concurrency' group must be a string."));
    };
    if group.trim().is_empty() {
        return Err(format!("{owner} 'concurrency' group cannot be empty."));
    }
    check_all_gha_exprs_closed(group).map_err(|()| {
        format!("{owner} 'concurrency' group contains an unclosed '${{{{' expression.")
    })?;
    let cancel = map.get("cancel-in-progress");
    if let Some(cancel_val) = cancel {
        validate_cancel_type(cancel_val, owner)?;
    }
    Ok((group.as_str(), cancel))
}

fn parse_concurrency_spec<'a>(
    concurrency: &'a Value,
    owner: &str,
) -> Result<(&'a str, Option<&'a Value>), String> {
    match concurrency {
        Value::String(s) => {
            if s.trim().is_empty() {
                return Err(format!("{owner} 'concurrency' block cannot be empty."));
            }
            check_all_gha_exprs_closed(s).map_err(|()| {
                format!("{owner} 'concurrency' contains an unclosed '${{{{' expression.")
            })?;
            Ok((s.as_str(), None))
        }
        Value::Object(map) => parse_concurrency_mapping(map, owner),
        _ => Err(format!(
            "{owner} 'concurrency' block must be a valid string or mapping."
        )),
    }
}

fn verify_stable_ref_scoped_group(
    group: &str,
    refs: ExprRefs,
    pattern: &str,
    sample: &str,
    owner: &str,
    is_root: bool,
) -> Result<(), String> {
    let ctx_a = PushSimContext::for_event(SimEvent::PushBranch(sample));
    let ctx_b = PushSimContext::for_event(SimEvent::PushBranch(sample))
        .with_run("1002", "2222222222222222222222222222222222222222");
    let (Ok((g_a, _)), Ok((g_b, _))) = (
        analyze_and_render_template(group, Some(&ctx_a)),
        analyze_and_render_template(group, Some(&ctx_b)),
    ) else {
        return Err(format!(
            "{owner} 'concurrency' group '{group}' could not be verified as stable and ref-scoped for push branch '{pattern}'."
        ));
    };
    if g_a != g_b {
        return Err(format!(
            "{owner} 'concurrency' group '{group}' varies across runs/commits on push branch '{pattern}' ('{g_a}' vs '{g_b}'); use a stable ref-scoped key instead of 'github.run_id' or 'github.sha'."
        ));
    }
    if is_root || refs.uses_pr_only_key {
        let other_branch = format!("{sample}-other");
        let ctx_other = PushSimContext::for_event(SimEvent::PushBranch(&other_branch));
        let Ok((g_other, _)) = analyze_and_render_template(group, Some(&ctx_other)) else {
            return Err(format!(
                "{owner} 'concurrency' group '{group}' could not be evaluated on distinct push branch '{other_branch}'."
            ));
        };
        if g_a == g_other {
            return Err(format!(
                "{owner} 'concurrency' group '{group}' does not distinguish push branch '{sample}' from '{other_branch}' (both evaluate to '{g_a}')."
            ));
        }
    }
    Ok(())
}

fn verify_cross_event_isolation(
    yaml: &Value,
    group: &str,
    base_branch: &str,
    owner: &str,
) -> Result<(), String> {
    let mut seen: Vec<(String, String)> = Vec::new();
    let mut check_event = |label: String, ctx: PushSimContext<'_>| -> Result<(), String> {
        let Ok((rendered, _)) = analyze_and_render_template(group, Some(&ctx)) else {
            return Err(format!(
                "{owner} 'concurrency' group '{group}' could not be evaluated for {label}."
            ));
        };
        if let Some((prev, _)) = seen.iter().find(|(_, g)| *g == rendered) {
            return Err(format!(
                "{owner} 'concurrency' group '{group}' collides between {prev} and {label} (both evaluate to '{rendered}')."
            ));
        }
        seen.push((label, rendered));
        Ok(())
    };
    check_event(
        format!("push branch '{base_branch}'"),
        PushSimContext::for_event(SimEvent::PushBranch(base_branch)),
    )?;
    for tag_pat in extract_push_list(yaml, "tags")? {
        let tag = sample_tag(&tag_pat);
        check_event(
            format!("push tag '{tag_pat}'"),
            PushSimContext::for_event(SimEvent::PushTag(&tag)),
        )?;
    }
    for (name, ev) in [
        ("merge_group", SimEvent::MergeGroup(base_branch)),
        ("schedule", SimEvent::Schedule(base_branch)),
    ] {
        if has_trigger(yaml, name) {
            check_event(name.to_string(), PushSimContext::for_event(ev))?;
        }
    }
    Ok(())
}

fn validate_cancel_false_for_ctx(
    cancel: Option<&Value>,
    ctx: &PushSimContext<'_>,
    context_desc: &str,
    owner: &str,
) -> Result<(), String> {
    let Some(cancel_val) = cancel else {
        return Ok(());
    };
    match cancel_val {
        Value::Bool(false) => Ok(()),
        Value::Bool(true) => Err(format!(
            "{owner} 'concurrency' cancel-in-progress cannot be 'true' for {context_desc}."
        )),
        Value::String(expr) => match eval_condition(expr, ctx) {
            Ok(false) => Ok(()),
            Ok(true) => Err(format!(
                "{owner} 'concurrency' cancel-in-progress '{expr}' cancels in-progress runs for {context_desc}."
            )),
            Err(()) => Err(format!(
                "{owner} 'concurrency' cancel-in-progress '{expr}' cannot be proven false for {context_desc}."
            )),
        },
        _ => Err(format!(
            "{owner} 'concurrency' cancel-in-progress must be a boolean or non-empty expression string."
        )),
    }
}

fn validate_push_branch_scope(
    group: &str,
    cancel: Option<&Value>,
    branches: &[String],
    owner: &str,
    is_root: bool,
    deploy_capable: bool,
) -> Result<(), String> {
    if branches.is_empty() {
        return Ok(());
    }
    let (_, refs) = analyze_and_render_template(group, None).map_err(|()| {
        format!("{owner} 'concurrency' group contains an invalid GitHub Actions expression.")
    })?;
    for pat in branches {
        for sample in sample_branches(pat) {
            verify_stable_ref_scoped_group(group, refs, pat, &sample, owner, is_root)?;
            if deploy_capable {
                let ctx = PushSimContext::for_event(SimEvent::PushBranch(&sample));
                let desc = format!("deploy-capable push branch '{pat}'");
                validate_cancel_false_for_ctx(cancel, &ctx, &desc, owner)?;
            }
        }
    }
    Ok(())
}

fn job_active_for_ctx(job_map: &serde_json::Map<String, Value>, ctx: &PushSimContext<'_>) -> bool {
    let Some(if_val) = job_map.get("if") else {
        return true;
    };
    match if_val {
        Value::Bool(b) => *b,
        Value::String(if_expr) => eval_condition(if_expr, ctx).unwrap_or(true),
        _ => true,
    }
}

fn validate_non_cancelling_events(
    yaml: &Value,
    cancel: Option<&Value>,
    base_branch: &str,
    owner: &str,
    job_map: Option<&serde_json::Map<String, Value>>,
) -> Result<(), String> {
    for (event_name, event) in [
        ("schedule", SimEvent::Schedule(base_branch)),
        ("workflow_dispatch", SimEvent::WorkflowDispatch(base_branch)),
    ] {
        if !has_trigger(yaml, event_name) {
            continue;
        }
        let ctx = PushSimContext::for_event(event);
        if job_map.is_none_or(|jm| job_active_for_ctx(jm, &ctx)) {
            validate_cancel_false_for_ctx(cancel, &ctx, &format!("{event_name} runs"), owner)?;
        }
    }
    Ok(())
}

fn active_push_branches_for_job(
    job_map: &serde_json::Map<String, Value>,
    branches: &[String],
) -> Vec<String> {
    branches
        .iter()
        .filter(|pat| {
            sample_branches(pat).iter().any(|sample| {
                let ctx = PushSimContext::for_event(SimEvent::PushBranch(sample));
                job_active_for_ctx(job_map, &ctx)
            })
        })
        .cloned()
        .collect()
}

pub(super) fn validate_concurrency_block(yaml: &Value) -> Result<(), String> {
    let concurrency = yaml
        .get("concurrency")
        .ok_or_else(|| "Workflow is missing a global 'concurrency' block.".to_string())?;
    let (root_group, root_cancel) = parse_concurrency_spec(concurrency, "Workflow")?;
    let push_branches = extract_push_list(yaml, "branches")?;
    let workflow_deploy = is_deploy_capable_workflow(yaml);
    let base_branch = push_branches
        .first()
        .and_then(|p| sample_branches(p).into_iter().next())
        .unwrap_or_else(|| "main".to_string());
    validate_push_branch_scope(
        root_group,
        root_cancel,
        &push_branches,
        "Workflow",
        true,
        workflow_deploy,
    )?;
    if !push_branches.is_empty() {
        verify_cross_event_isolation(yaml, root_group, &base_branch, "Workflow")?;
    }
    validate_non_cancelling_events(yaml, root_cancel, &base_branch, "Workflow", None)?;

    let jobs = match yaml.get("jobs") {
        Some(Value::Object(map)) => map,
        Some(_) => return Err("Workflow 'jobs' block must be a mapping.".to_string()),
        None => return Ok(()),
    };
    for (job_name, job_val) in jobs {
        let Some(job_map) = job_val.as_object() else {
            return Err(format!("Job '{job_name}' must be a mapping."));
        };
        let Some(job_conc) = job_map.get("concurrency") else {
            continue;
        };
        let owner = format!("Job '{job_name}'");
        let (job_group, job_cancel) = parse_concurrency_spec(job_conc, &owner)?;
        let job_branches = active_push_branches_for_job(job_map, &push_branches);
        let job_deploy = is_deploy_capable_job(job_map);
        validate_push_branch_scope(
            job_group,
            job_cancel,
            &job_branches,
            &owner,
            false,
            job_deploy,
        )?;
        validate_non_cancelling_events(yaml, job_cancel, &base_branch, &owner, Some(job_map))?;
    }
    Ok(())
}
