//! Declarative `[package.metadata.oxidize]` schema and pure-`std` workspace discovery.

use crate::toml_lite::{
    extract_section_body, parse_bool_str, parse_package_name_std, parse_patched_crates_std,
    parse_workspace_members_std, unquote_str,
};
use std::fs;
use std::path::Path;

/// Canonical architectural tier declared in `[package.metadata.oxidize].tier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TierKind {
    /// Tier 0 (`crates/00_foundation`): zero-dependency / foundational primitives and proc-macros.
    Foundation00,
    /// Tier 1 (`crates/01_pure`): pure mathematical substrates, core diagnostics, registries, VFS, and AST infrastructure.
    Pure01,
    /// Tier 2 (`crates/02_engines`): `#![no_std]`-capable mathematical and numerical engines.
    Engines02,
    /// Tier 3 (`crates/03_domains`): scientific and applied domain crates.
    Domains03,
    /// Tier 4 (`crates/04_bindings`): library facades, doctest harnesses, and verification bindings.
    Bindings04,
    /// Application tier (`apps/`): CLI, GUI, verification runner, and developer task binaries.
    Apps,
    /// Vendored third-party crate patched via `[patch.crates-io]`.
    Vendored,
}

impl TierKind {
    /// Parses a canonical tier identifier string.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "00_foundation" => Some(Self::Foundation00),
            "01_pure" => Some(Self::Pure01),
            "02_engines" => Some(Self::Engines02),
            "03_domains" => Some(Self::Domains03),
            "04_bindings" => Some(Self::Bindings04),
            "apps" => Some(Self::Apps),
            "vendored" => Some(Self::Vendored),
            _ => None,
        }
    }

    /// Returns the canonical manifest string representation for this tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Foundation00 => "00_foundation",
            Self::Pure01 => "01_pure",
            Self::Engines02 => "02_engines",
            Self::Domains03 => "03_domains",
            Self::Bindings04 => "04_bindings",
            Self::Apps => "apps",
            Self::Vendored => "vendored",
        }
    }

    /// Returns the monotonic dependency rank (`0..=5`) for first-party tiers.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Foundation00 | Self::Vendored => 0,
            Self::Pure01 => 1,
            Self::Engines02 => 2,
            Self::Domains03 => 3,
            Self::Bindings04 => 4,
            Self::Apps => 5,
        }
    }

    /// Expected directory prefix (`crates/<tier>/` or `apps/`) for relocated first-party crates.
    #[must_use]
    pub const fn expected_dir_prefix(self) -> Option<&'static str> {
        match self {
            Self::Foundation00 => Some("crates/00_foundation/"),
            Self::Pure01 => Some("crates/01_pure/"),
            Self::Engines02 => Some("crates/02_engines/"),
            Self::Domains03 => Some("crates/03_domains/"),
            Self::Bindings04 => Some("crates/04_bindings/"),
            Self::Apps => Some("apps/"),
            Self::Vendored => None,
        }
    }

    /// Infers the tier implied by a relocated member directory path (`crates/<tier>/<pkg>` or `apps/<pkg>`), if any.
    #[must_use]
    pub fn from_member_path(member_dir: &str) -> Option<Self> {
        let norm = member_dir.trim().trim_start_matches("./");
        if let Some(rest) = norm.strip_prefix("crates/") {
            let first = rest.split('/').next()?;
            return Self::parse_str(first);
        }
        if norm.starts_with("apps/") {
            return Some(Self::Apps);
        }
        None
    }
}

/// Release versioning role declared in `[package.metadata.oxidize].release_role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReleaseRole {
    /// First-party published/packaged crate inheriting `version.workspace = true`.
    Release,
    /// Internal tooling, proc-macro, or verification harness pinned to `0.1.0`.
    Internal,
    /// Vendored upstream crate patched via `[patch.crates-io]`.
    Vendored,
}

impl ReleaseRole {
    /// Parses a `release_role` string value.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "release" => Some(Self::Release),
            "internal" => Some(Self::Internal),
            "vendored" => Some(Self::Vendored),
            _ => None,
        }
    }

    /// Returns the canonical TOML string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::Internal => "internal",
            Self::Vendored => "vendored",
        }
    }
}

/// Public facade participation role declared in `[package.metadata.oxidize].facade_role`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FacadeRole {
    /// Crate is not part of the public mathematical facade surface.
    #[default]
    None,
    /// Tier 0 / Tier 1 foundational crate re-exported directly on the facade.
    Foundation,
    /// Tier 2 numerical engine crate re-exported with error parity on the facade.
    Engine,
    /// Tier 3 scientific or pure-math domain crate feature-gated on the facade.
    Domain,
    /// Primary library facade crate (`oxidizemath`, or `math_explorer` prior to split).
    Facade,
    /// Transitional compatibility facade re-exporting the primary facade (`math_explorer`).
    CompatFacade,
}

impl FacadeRole {
    /// Parses a `facade_role` string value.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "none" => Some(Self::None),
            "foundation" => Some(Self::Foundation),
            "engine" => Some(Self::Engine),
            "domain" => Some(Self::Domain),
            "facade" => Some(Self::Facade),
            "compat_facade" => Some(Self::CompatFacade),
            _ => None,
        }
    }

    /// Returns the canonical TOML string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Foundation => "foundation",
            Self::Engine => "engine",
            Self::Domain => "domain",
            Self::Facade => "facade",
            Self::CompatFacade => "compat_facade",
        }
    }
}

/// GUI application architecture role declared in `[package.metadata.oxidize].gui_role`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GuiRole {
    /// Crate is not part of the interactive GUI application stack.
    #[default]
    None,
    /// Top-level desktop and WebAssembly GUI application shell (`math_explorer_gui`).
    Shell,
    /// Shared GUI framework crate defining capability traits and runtime (`gui_framework`).
    Framework,
    /// Domain-scoped GUI workbench crate registering tabs (`gui_workbench_*`).
    Workbench,
}

impl GuiRole {
    /// Parses a `gui_role` string value (`none`, `shell`, `framework`, or `workbench`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "none" => Some(Self::None),
            "shell" => Some(Self::Shell),
            "framework" => Some(Self::Framework),
            "workbench" => Some(Self::Workbench),
            _ => None,
        }
    }

    /// Returns the canonical TOML string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Shell => "shell",
            Self::Framework => "framework",
            Self::Workbench => "workbench",
        }
    }

    /// Returns `true` when this role participates in the GUI application stack.
    #[must_use]
    pub const fn is_gui(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Crate-level qualification maturity declared in `[package.metadata.oxidize].maturity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaturityLevel {
    /// Research prototype or fluid surface without SemVer baseline locking.
    Experimental,
    /// Verified non-stub implementation with assertion density and golden fixtures.
    Validated,
    /// Formally proven, zero-allocation, SemVer-locked mathematical substrate.
    Certified,
}

impl MaturityLevel {
    /// Parses a `maturity` label (`Experimental`, `Validated`, or `Certified`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "Experimental" => Some(Self::Experimental),
            "Validated" => Some(Self::Validated),
            "Certified" => Some(Self::Certified),
            _ => None,
        }
    }

    /// Returns the canonical TOML string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Experimental => "Experimental",
            Self::Validated => "Validated",
            Self::Certified => "Certified",
        }
    }
}

/// Parsed `[package.metadata.oxidize]` block from a workspace member `Cargo.toml`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OxidizeMetadata {
    /// Architectural tier (`00_foundation`..`04_bindings`, `apps`, or `vendored`).
    pub tier: Option<TierKind>,
    /// Release versioning policy (`release`, `internal`, or `vendored`).
    pub release_role: Option<ReleaseRole>,
    /// Role in the public library facade (`none`, `foundation`, `engine`, `domain`, `facade`, `compat_facade`).
    pub facade_role: FacadeRole,
    /// Role in the interactive GUI application stack (`none`, `shell`, `framework`, or `workbench`).
    pub gui_role: GuiRole,
    /// Inner module / feature name exposed on the facade for `domain` crates (e.g. `"ai"`, `"pure_math"`).
    pub facade_module: Option<String>,
    /// Whether this crate participates in `[cite:...]` and `#[verified]` traceability scanning.
    pub traceability: Option<bool>,
    /// Optional crate-relative source subdirectory scanned by traceability (defaults to `"src"`).
    pub traceability_subdir: Option<String>,
    /// Whether public computational functions must carry 4-part mathematical rustdoc contracts.
    pub math_contract: Option<bool>,
    /// Explicit crate maturity tier (`Experimental`, `Validated`, or `Certified`).
    pub maturity: Option<MaturityLevel>,
    /// Whether this crate compiles and runs tests on `wasm32-unknown-unknown`.
    pub wasm_target: Option<bool>,
    /// Whether this crate requires `theory_verification!` / `stochastic_signature_verification!` contracts.
    pub theory_verified: Option<bool>,
    /// Whether this crate requires Tier 5 `tests/security_*.rs` numerical boundary suites.
    pub security_required: Option<bool>,
}

/// Discovered workspace member package paired with its `[package.metadata.oxidize]` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspacePackageMeta {
    /// Workspace-relative member directory path from `[workspace].members`.
    pub member_path: String,
    /// Cargo `[package].name` identifier.
    pub package_name: String,
    /// Parsed `[package.metadata.oxidize]` fields.
    pub metadata: OxidizeMetadata,
    /// Whether this crate is patched under `[patch.crates-io]` in root `Cargo.toml`.
    pub is_vendored_patch: bool,
}

impl WorkspacePackageMeta {
    /// Effective architectural tier, defaulting `[patch.crates-io]` crates to [`TierKind::Vendored`].
    #[must_use]
    pub fn effective_tier(&self) -> Option<TierKind> {
        self.metadata
            .tier
            .or_else(|| self.is_vendored_patch.then_some(TierKind::Vendored))
    }

    /// Effective release role, defaulting `[patch.crates-io]` crates to [`ReleaseRole::Vendored`].
    #[must_use]
    pub fn effective_release_role(&self) -> Option<ReleaseRole> {
        self.metadata
            .release_role
            .or_else(|| self.is_vendored_patch.then_some(ReleaseRole::Vendored))
    }

    /// Returns `true` when this crate participates in AST traceability scanning.
    #[must_use]
    pub fn participates_in_traceability(&self) -> bool {
        self.metadata
            .traceability
            .unwrap_or(!self.is_vendored_patch)
    }

    /// Returns the crate-relative source subdirectory scanned by traceability (`"src"` by default).
    #[must_use]
    pub fn traceability_subdir(&self) -> &str {
        self.metadata
            .traceability_subdir
            .as_deref()
            .unwrap_or("src")
    }

    /// Returns `true` when 4-part mathematical rustdoc contracts are enforced on this crate.
    #[must_use]
    pub fn has_math_contract(&self) -> bool {
        self.metadata.math_contract.unwrap_or(matches!(
            self.metadata.facade_role,
            FacadeRole::Engine | FacadeRole::Domain
        ))
    }

    /// Returns `true` when this crate is part of the GUI application stack (`shell`, `framework`, or `workbench`).
    #[must_use]
    pub fn is_gui_crate(&self) -> bool {
        self.metadata.gui_role.is_gui()
    }

    /// Returns `true` when this crate is eligible for `wasm32-unknown-unknown` builds/tests.
    #[must_use]
    pub fn is_wasm_target(&self) -> bool {
        self.metadata.wasm_target.unwrap_or(true)
    }

    /// Returns `true` when this crate requires `theory_verification!` contracts.
    #[must_use]
    pub fn is_theory_verified(&self) -> bool {
        self.metadata
            .theory_verified
            .unwrap_or(self.metadata.facade_role == FacadeRole::Domain)
    }

    /// Returns `true` when this crate requires `tests/security_*.rs` suites.
    ///
    /// Defaults to `true` for [`FacadeRole::Engine`] and [`FacadeRole::Domain`] crates
    /// (matching [`Self::has_math_contract`]).
    #[must_use]
    pub fn is_security_required(&self) -> bool {
        self.metadata.security_required.unwrap_or(matches!(
            self.metadata.facade_role,
            FacadeRole::Engine | FacadeRole::Domain
        ))
    }

    /// Returns `true` when workspace policy mandates `security_required = true` for this crate.
    ///
    /// Any crate in [`TierKind::Engines02`] or [`TierKind::Domains03`] (or with
    /// [`FacadeRole::Engine`] / [`FacadeRole::Domain`]) at [`MaturityLevel::Validated`] or
    /// [`MaturityLevel::Certified`] maturity cannot self-exempt from Tier 5 security suites.
    #[must_use]
    pub fn is_security_mandatory(&self) -> bool {
        let in_mandatory_tier_or_role = matches!(
            self.effective_tier(),
            Some(TierKind::Engines02 | TierKind::Domains03)
        ) || matches!(
            self.metadata.facade_role,
            FacadeRole::Engine | FacadeRole::Domain
        );
        let in_mandatory_maturity = matches!(
            self.metadata.maturity,
            Some(MaturityLevel::Validated | MaturityLevel::Certified)
        );
        in_mandatory_tier_or_role && in_mandatory_maturity
    }
}

/// Parses `[package.metadata.oxidize]` from a `Cargo.toml` string using only `std`.
#[must_use]
pub fn parse_oxidize_metadata_std(manifest_content: &str) -> OxidizeMetadata {
    let Some(body) = extract_section_body(manifest_content, "package.metadata.oxidize") else {
        return OxidizeMetadata::default();
    };
    let mut meta = OxidizeMetadata::default();
    for line in body.lines() {
        let Some((raw_k, raw_v)) = line.split_once('=') else {
            continue;
        };
        match raw_k.trim() {
            "tier" => meta.tier = unquote_str(raw_v).and_then(|s| TierKind::parse_str(&s)),
            "release_role" => {
                meta.release_role = unquote_str(raw_v).and_then(|s| ReleaseRole::parse_str(&s));
            }
            "facade_role" => {
                if let Some(role) = unquote_str(raw_v).and_then(|s| FacadeRole::parse_str(&s)) {
                    meta.facade_role = role;
                }
            }
            "gui_role" => {
                if let Some(role) = unquote_str(raw_v).and_then(|s| GuiRole::parse_str(&s)) {
                    meta.gui_role = role;
                }
            }
            "facade_module" => meta.facade_module = unquote_str(raw_v),
            "traceability" => meta.traceability = parse_bool_str(raw_v),
            "traceability_subdir" => meta.traceability_subdir = unquote_str(raw_v),
            "math_contract" => meta.math_contract = parse_bool_str(raw_v),
            "maturity" => {
                meta.maturity = unquote_str(raw_v).and_then(|s| MaturityLevel::parse_str(&s));
            }
            "wasm_target" => meta.wasm_target = parse_bool_str(raw_v),
            "theory_verified" => meta.theory_verified = parse_bool_str(raw_v),
            "security_required" => meta.security_required = parse_bool_str(raw_v),
            _ => {}
        }
    }
    meta
}

/// Discovers all workspace member packages and their `[package.metadata.oxidize]` declarations using only `std`.
pub fn discover_workspace_packages_std(
    workspace_root: &Path,
) -> Result<Vec<WorkspacePackageMeta>, crate::WorkspaceError> {
    let root_manifest = workspace_root.join("Cargo.toml");
    let root_toml =
        fs::read_to_string(&root_manifest).map_err(|e| crate::WorkspaceError::ManifestIo {
            path: root_manifest.display().to_string(),
            reason: e.to_string(),
        })?;
    let members = parse_workspace_members_std(&root_toml)?;
    let patched = parse_patched_crates_std(&root_toml);
    let mut pkgs = Vec::with_capacity(members.len());
    for member in members {
        let norm_member = member
            .replace('\\', "/")
            .trim_start_matches("./")
            .trim_end_matches('/')
            .to_string();
        let manifest_path = workspace_root.join(&norm_member).join("Cargo.toml");
        let manifest =
            fs::read_to_string(&manifest_path).map_err(|e| crate::WorkspaceError::ManifestIo {
                path: manifest_path.display().to_string(),
                reason: e.to_string(),
            })?;
        let package_name = parse_package_name_std(&manifest).ok_or_else(|| {
            crate::WorkspaceError::MissingPackageField {
                path: manifest_path.display().to_string(),
                field: "package.name",
            }
        })?;
        let metadata = parse_oxidize_metadata_std(&manifest);
        let is_vendored_patch = patched.iter().any(|p| p == &package_name);
        pkgs.push(WorkspacePackageMeta {
            member_path: norm_member,
            package_name,
            metadata,
            is_vendored_patch,
        });
    }
    Ok(pkgs)
}
