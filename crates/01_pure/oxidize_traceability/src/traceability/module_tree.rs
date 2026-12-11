//! Standard Rust module tree and `#[path = "..."]` submodule resolution helpers.

use crate::ast_visitor::ExternalSubmodule;
use std::collections::{HashMap, HashSet};

fn is_dedicated_test_entry(name: &str) -> bool {
    if name == "tests" {
        return true;
    }
    let Some(stem) = name.strip_suffix(".rs") else {
        return false;
    };
    stem == "tests" || stem.ends_with("_tests") || stem.starts_with("tests_")
}

pub(super) fn module_parent_dir(norm_file_path: &str) -> String {
    norm_file_path
        .rsplit_once('/')
        .map_or_else(String::new, |(parent, _)| parent.to_string())
}

pub(super) fn module_child_dir(norm_file_path: &str) -> String {
    let mut dir_parts: Vec<&str> = norm_file_path.split('/').collect();
    let is_mod_rs = norm_file_path.ends_with("mod.rs")
        || norm_file_path.ends_with("lib.rs")
        || norm_file_path.ends_with("main.rs");
    if is_mod_rs {
        dir_parts.pop();
    } else if let Some(stem) = dir_parts.pop().map(|s| s.strip_suffix(".rs").unwrap_or(s)) {
        dir_parts.push(stem);
    }
    dir_parts.join("/")
}

fn normalize_relative_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

impl<V: crate::vfs::VirtualFileSystem> super::TraceabilityEngine<V> {
    async fn probe_optional_source(
        &self,
        norm_path: &str,
        cache: &super::AstCache,
        pending: &mut Vec<(String, String)>,
        queued: &mut HashSet<String>,
    ) -> Result<bool, std::io::Error> {
        let key = super::AstCache::normalize_key(norm_path);
        if cache.has_entry_or_summary(&key) || queued.contains(&key) {
            return Ok(true);
        }
        if let Some(content) = self.read_optional_file(norm_path).await? {
            queued.insert(key.clone());
            pending.push((key, content));
            return Ok(true);
        }
        Ok(false)
    }

    async fn resolve_submodule_target(
        &self,
        parent_dir: &str,
        dir_path: &str,
        submodule: &ExternalSubmodule,
        cache: &super::AstCache,
        pending: &mut Vec<(String, String)>,
        queued: &mut HashSet<String>,
    ) -> Result<Option<String>, std::io::Error> {
        if let Some(rel_path) = &submodule.custom_path {
            let custom = normalize_relative_path(&crate::path_utils::join_and_normalize(
                parent_dir,
                rel_path.trim_start_matches("./"),
            ));
            return Ok(self
                .probe_optional_source(&custom, cache, pending, queued)
                .await?
                .then_some(custom));
        }
        let path1 =
            crate::path_utils::join_and_normalize(dir_path, format!("{}.rs", submodule.ident));
        if self
            .probe_optional_source(&path1, cache, pending, queued)
            .await?
        {
            return Ok(Some(path1));
        }
        let path2 =
            crate::path_utils::join_and_normalize(dir_path, format!("{}/mod.rs", submodule.ident));
        Ok(self
            .probe_optional_source(&path2, cache, pending, queued)
            .await?
            .then_some(path2))
    }

    pub(super) async fn gather_active_files(
        &self,
        code_dirs: &[&str],
        active_files: &mut HashSet<String>,
        inherited_opt_outs: &mut HashMap<String, String>,
        opt_out_rules: &[super::debt_floors::OptOutAllowRule],
        cache: &mut super::AstCache,
    ) -> Result<(), std::io::Error> {
        let mut wave: Vec<(String, Option<String>)> = Vec::new();
        let mut pending: Vec<(String, String)> = Vec::new();
        let mut queued: HashSet<String> = HashSet::new();
        let mut fallback_dirs: Vec<String> = Vec::new();

        for dir in code_dirs {
            let normalized = crate::path_utils::normalize_path(dir);
            let mut has_entrypoint = false;
            for entry_name in ["lib.rs", "main.rs", "mod.rs"] {
                let entry = crate::path_utils::join_and_normalize(&normalized, entry_name);
                if self
                    .probe_optional_source(&entry, cache, &mut pending, &mut queued)
                    .await?
                {
                    wave.push((entry, None));
                    has_entrypoint = true;
                }
            }
            if !has_entrypoint {
                fallback_dirs.push(normalized);
            }
        }

        self.expand_module_waves(
            wave,
            pending,
            active_files,
            inherited_opt_outs,
            opt_out_rules,
            cache,
        )
        .await?;

        let mut fallback_files: Vec<String> = Vec::new();
        for dir in fallback_dirs {
            self.gather_files_fallback(&dir, &mut fallback_files)
                .await?;
        }
        self.preload_and_summarize_fallback(fallback_files, active_files, cache)
            .await?;
        Ok(())
    }

    fn record_inherited_opt_out(
        norm_file_path: &str,
        summary: &super::FileAstSummary,
        parent_opt_out: &Option<String>,
        opt_out_rules: &[super::debt_floors::OptOutAllowRule],
        inherited_opt_outs: &mut HashMap<String, String>,
    ) {
        let child_verified_or_empty = !summary.citations.is_empty()
            || (summary.parsed_ok
                && (summary.prod_funcs == 0
                    || summary.verified_funcs > 0
                    || !summary.verified_modules.is_empty()));
        if summary.file_level_opt_out.is_none()
            && !child_verified_or_empty
            && let Some(reason) = parent_opt_out
            && super::debt_floors::is_opt_out_rule_allowed(opt_out_rules, norm_file_path, reason)
        {
            inherited_opt_outs.insert(norm_file_path.to_string(), reason.clone());
        }
    }

    async fn expand_module_waves(
        &self,
        mut wave: Vec<(String, Option<String>)>,
        mut pending: Vec<(String, String)>,
        active_files: &mut HashSet<String>,
        inherited_opt_outs: &mut HashMap<String, String>,
        opt_out_rules: &[super::debt_floors::OptOutAllowRule],
        cache: &mut super::AstCache,
    ) -> Result<(), std::io::Error> {
        cache.ensure_disk_cache_loaded();
        while !wave.is_empty() {
            if !pending.is_empty() {
                cache.summarize_sources_batch(std::mem::take(&mut pending));
            }
            let mut next_wave: Vec<(String, Option<String>)> = Vec::new();
            let mut next_pending: Vec<(String, String)> = Vec::new();
            let mut next_queued: HashSet<String> = HashSet::new();

            for (norm_file_path, parent_opt_out) in wave {
                if active_files.contains(&norm_file_path) {
                    continue;
                }
                let key = super::AstCache::normalize_key(&norm_file_path);
                let Some(summary) = cache.get_or_compute_summary(&key) else {
                    continue;
                };
                if summary.requires_cfg_test {
                    continue;
                }
                Self::record_inherited_opt_out(
                    &norm_file_path,
                    summary,
                    &parent_opt_out,
                    opt_out_rules,
                    inherited_opt_outs,
                );
                let effective_opt_out = summary.file_level_opt_out.clone().or(parent_opt_out);
                let submodules = summary.external_submodules.clone();
                active_files.insert(norm_file_path.clone());

                let parent_dir = module_parent_dir(&norm_file_path);
                let dir_path = module_child_dir(&norm_file_path);
                for submodule in &submodules {
                    if let Some(target) = self
                        .resolve_submodule_target(
                            &parent_dir,
                            &dir_path,
                            submodule,
                            cache,
                            &mut next_pending,
                            &mut next_queued,
                        )
                        .await?
                    {
                        next_wave.push((target, effective_opt_out.clone()));
                    }
                }
            }
            wave = next_wave;
            pending = next_pending;
        }
        cache.flush_disk_cache();
        Ok(())
    }

    async fn gather_files_fallback(
        &self,
        start_dir: &str,
        discovered: &mut Vec<String>,
    ) -> Result<(), std::io::Error> {
        let mut stack = vec![start_dir.to_string()];
        while let Some(current_dir) = stack.pop() {
            let entries = match self.vfs.list_dir(&current_dir).await {
                Ok(entries) => entries,
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    continue;
                }
                Err(err) => return Err(err),
            };
            for name in entries {
                if is_dedicated_test_entry(&name) {
                    continue;
                }
                let path = crate::path_utils::join_and_normalize(&current_dir, &name);
                if name.ends_with(".rs") {
                    discovered.push(path);
                } else if !name.contains('.') {
                    stack.push(path);
                }
            }
        }
        Ok(())
    }

    async fn preload_and_summarize_fallback(
        &self,
        fallback_files: Vec<String>,
        active_files: &mut HashSet<String>,
        cache: &mut super::AstCache,
    ) -> Result<(), std::io::Error> {
        let mut pending: Vec<(String, String)> = Vec::new();
        let mut queued: HashSet<String> = HashSet::new();
        for path in fallback_files {
            if active_files.insert(path.clone()) {
                let key = super::AstCache::normalize_key(&path);
                if !cache.has_entry_or_summary(&key)
                    && queued.insert(key.clone())
                    && let Some(content) = self.read_optional_file(&path).await?
                {
                    pending.push((key, content));
                }
            }
        }
        if !pending.is_empty() {
            cache.summarize_sources_batch(pending);
        }
        Ok(())
    }
}
