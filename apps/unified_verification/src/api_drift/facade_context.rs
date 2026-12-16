use crate::doc_audit::manifest_model::WorkspaceManifestModel;
use oxidize_traceability::traceability::MaturityRegistry;
use std::collections::BTreeSet;
use std::path::Path;

pub(crate) struct FacadeContext {
    pub has_manifest: bool,
    pub facade_dir: String,
    pub facade_pkg_names: BTreeSet<String>,
    pub reachable_pkgs: BTreeSet<String>,
    pub foundation_facade_pkgs: BTreeSet<String>,
    pub engine_pkgs: BTreeSet<String>,
    pub tier2_engine_pkgs: BTreeSet<String>,
    pub engine_and_domain_dirs: Vec<(String, String)>,
    pub domain_mods: Vec<(String, String)>,
    pub domain_pkg_mods: Vec<(String, String)>,
    pub umbrella_crates: Vec<(String, String)>,
}

impl FacadeContext {
    pub(crate) fn from_workspace(workspace_root: &Path) -> Option<Self> {
        let model = WorkspaceManifestModel::load(workspace_root).ok()?;
        Self::from_manifest_model(workspace_root, &model)
    }

    fn from_manifest_model(workspace_root: &Path, model: &WorkspaceManifestModel) -> Option<Self> {
        let facade = model.primary_facade_pkg()?;
        if !workspace_root
            .join(&facade.member_dir)
            .join("src/lib.rs")
            .is_file()
        {
            return None;
        }
        let facade_pkg_names: BTreeSet<String> = model
            .facade_pkgs()
            .into_iter()
            .map(|p| p.name.clone())
            .collect();
        let mut reachable_pkgs = facade_pkg_names.clone();
        for p in model
            .foundation_facade_pkgs()
            .into_iter()
            .chain(model.engine_pkgs())
            .chain(model.domain_pkgs())
        {
            reachable_pkgs.insert(p.name.clone());
        }
        let foundation_facade_pkgs: BTreeSet<String> = model
            .foundation_facade_pkgs()
            .into_iter()
            .map(|p| p.name.clone())
            .collect();
        let engine_pkgs: BTreeSet<String> = model
            .engine_pkgs()
            .into_iter()
            .map(|p| p.name.clone())
            .collect();
        let tier2_engine_pkgs: BTreeSet<String> = engine_pkgs
            .iter()
            .filter(|name| name.as_str() != "math_commons")
            .cloned()
            .collect();
        let engine_and_domain_dirs: Vec<(String, String)> = model
            .engine_pkgs()
            .into_iter()
            .chain(model.domain_pkgs())
            .map(|p| (p.name.clone(), p.member_dir.clone()))
            .collect();
        let domain_mods = collect_domain_mods_from_model(model);
        let domain_pkg_mods = collect_domain_pkg_mods_from_model(model);
        let umbrella_crates = collect_umbrellas_from_model(model);
        Some(Self {
            has_manifest: true,
            facade_dir: facade.member_dir.clone(),
            facade_pkg_names,
            reachable_pkgs,
            foundation_facade_pkgs,
            engine_pkgs,
            tier2_engine_pkgs,
            engine_and_domain_dirs,
            domain_mods,
            domain_pkg_mods,
            umbrella_crates,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test_packages(reachable: &[&str], tier2_engines: &[&str]) -> Self {
        Self {
            has_manifest: true,
            facade_dir: "oxidizemath".to_string(),
            facade_pkg_names: ["oxidizemath".to_string(), "math_explorer".to_string()]
                .into_iter()
                .collect(),
            reachable_pkgs: reachable.iter().map(|s| (*s).to_string()).collect(),
            foundation_facade_pkgs: BTreeSet::new(),
            engine_pkgs: tier2_engines.iter().map(|s| (*s).to_string()).collect(),
            tier2_engine_pkgs: tier2_engines.iter().map(|s| (*s).to_string()).collect(),
            engine_and_domain_dirs: Vec::new(),
            domain_mods: Vec::new(),
            domain_pkg_mods: Vec::new(),
            umbrella_crates: Vec::new(),
        }
    }
}

fn collect_domain_mods_from_model(model: &WorkspaceManifestModel) -> Vec<(String, String)> {
    model
        .domain_pkgs()
        .into_iter()
        .map(|p| {
            let m = p
                .metadata
                .facade_module
                .clone()
                .unwrap_or_else(|| p.name.trim_start_matches("domain_").to_string());
            (p.member_dir.clone(), m)
        })
        .collect()
}

fn collect_domain_pkg_mods_from_model(model: &WorkspaceManifestModel) -> Vec<(String, String)> {
    model
        .domain_pkgs()
        .into_iter()
        .map(|p| {
            let m = p
                .metadata
                .facade_module
                .clone()
                .unwrap_or_else(|| p.name.trim_start_matches("domain_").to_string());
            (p.name.clone(), m)
        })
        .collect()
}

fn collect_umbrellas_from_model(model: &WorkspaceManifestModel) -> Vec<(String, String)> {
    let mut umbrella_crates = Vec::new();
    if let Some(mc) = model.packages_by_name.get("math_commons") {
        umbrella_crates.push((mc.name.clone(), mc.member_dir.clone()));
    }
    for p in model.domain_pkgs() {
        umbrella_crates.push((p.name.clone(), p.member_dir.clone()));
    }
    umbrella_crates
}

pub(crate) fn split_api_key(key: &str) -> Option<(&str, &str)> {
    let norm = key.trim_start_matches("./");
    if let Some((pkg, rel)) = norm.split_once(':')
        && !pkg.is_empty()
        && !pkg.contains('/')
    {
        return Some((pkg, rel));
    }
    let pkg = MaturityRegistry::crate_for_repo_path(norm)?;
    let src_idx = norm.find("/src/")?;
    Some((pkg, &norm[src_idx + 1..]))
}

pub(crate) fn is_facade_reachable_file(ctx: &FacadeContext, key: &str) -> bool {
    let Some((pkg, rel)) = split_api_key(key) else {
        return false;
    };
    if pkg == "oxidize_core" {
        return rel.starts_with("src/mesh/") || rel == "src/rng.rs";
    }
    ctx.reachable_pkgs.contains(pkg)
}

pub(crate) fn is_tier2_engine_file(ctx: &FacadeContext, key: &str) -> bool {
    split_api_key(key).is_some_and(|(pkg, _)| ctx.tier2_engine_pkgs.contains(pkg))
}

pub(crate) fn is_any_facade_pkg_file(ctx: &FacadeContext, key: &str) -> bool {
    split_api_key(key).is_some_and(|(pkg, _)| ctx.facade_pkg_names.contains(pkg))
}
