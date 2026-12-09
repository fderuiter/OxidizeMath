//! Decentralized [`crate::tabs::TabDescriptor`] and [`crate::framework::ToolMetadata`] lookup
//! indices built directly from static `inventory` descriptors with zero heap tab instantiation.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::app::AcademicDomain;
use crate::framework::ToolMetadata;
use crate::tabs::TabDescriptor;
use std::collections::BTreeMap;
use std::sync::OnceLock;

struct TabMetadataIndex {
    by_slug: BTreeMap<&'static str, &'static TabDescriptor>,
    by_name: BTreeMap<&'static str, &'static TabDescriptor>,
}

fn tab_metadata_index() -> &'static TabMetadataIndex {
    static INDEX: OnceLock<TabMetadataIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut by_slug = BTreeMap::new();
        let mut by_name = BTreeMap::new();
        for descriptor in crate::tabs::sorted_tab_descriptors() {
            by_slug.insert(descriptor.id, descriptor);
            by_name.insert(descriptor.display_name, descriptor);
            for &alias in descriptor.legacy_aliases {
                by_slug.entry(alias).or_insert(descriptor);
            }
        }
        TabMetadataIndex { by_slug, by_name }
    })
}

fn tool_metadata_index() -> &'static BTreeMap<&'static str, &'static ToolMetadata> {
    static TOOL_INDEX: OnceLock<BTreeMap<&'static str, &'static ToolMetadata>> = OnceLock::new();
    TOOL_INDEX.get_or_init(|| {
        let mut by_id = BTreeMap::new();
        for meta in inventory::iter::<ToolMetadata> {
            by_id.entry(meta.id).or_insert(meta);
        }
        by_id
    })
}

/// Resolves the registered [`TabDescriptor`] for a canonical slug or legacy alias.
#[must_use]
pub(crate) fn tab_descriptor_by_slug(slug: &str) -> Option<&'static TabDescriptor> {
    let trimmed = slug.trim();
    let index = tab_metadata_index();
    index.by_slug.get(trimmed).copied().or_else(|| {
        index
            .by_slug
            .iter()
            .find_map(|(&key, &desc)| key.eq_ignore_ascii_case(trimmed).then_some(desc))
    })
}

/// Resolves the registered [`TabDescriptor`] for a user-facing tab display name.
#[must_use]
pub(crate) fn tab_descriptor_by_name(name: &str) -> Option<&'static TabDescriptor> {
    tab_metadata_index().by_name.get(name.trim()).copied()
}

/// Resolves the canonical [`TabDescriptor::id`] for a tab slug or legacy alias.
#[must_use]
pub(crate) fn canonical_tab_slug(slug: &str) -> Option<&'static str> {
    tab_descriptor_by_slug(slug).map(|desc| desc.id)
}

/// Resolves `slug` to its canonical [`TabDescriptor::id`] when registered, or returns `slug.trim()`.
#[must_use]
pub(crate) fn resolve_canonical_slug(slug: &str) -> &str {
    let trimmed = slug.trim();
    canonical_tab_slug(trimmed).unwrap_or(trimmed)
}

/// Returns `true` when `a` and `b` refer to the same canonical tab slug (including legacy aliases).
#[must_use]
pub(crate) fn domains_equivalent(a: &str, b: &str) -> bool {
    let ca = resolve_canonical_slug(a);
    let cb = resolve_canonical_slug(b);
    ca.eq_ignore_ascii_case(cb)
}

/// Resolves the user-facing [`TabDescriptor::display_name`] for a registered slug or legacy alias.
#[must_use]
pub(crate) fn tab_name_by_slug(slug: &str) -> Option<&'static str> {
    tab_descriptor_by_slug(slug).map(|desc| desc.display_name)
}

/// Resolves the canonical [`TabDescriptor::id`] for a user-facing tab display name.
#[must_use]
pub(crate) fn tab_slug_by_name(name: &str) -> Option<&'static str> {
    tab_descriptor_by_name(name).map(|desc| desc.id)
}

/// Resolves the [`AcademicDomain`] for a registered tab slug or legacy alias.
#[must_use]
pub(crate) fn academic_domain_by_slug(slug: &str) -> Option<AcademicDomain> {
    tab_descriptor_by_slug(slug).map(|desc| desc.academic_domain)
}

/// Resolves the [`AcademicDomain`] for a user-facing tab display name.
#[must_use]
pub(crate) fn academic_domain_by_name(name: &str) -> Option<AcademicDomain> {
    tab_descriptor_by_name(name).map(|desc| desc.academic_domain)
}

/// Returns the static `traceability.toml` module tokens registered on the tab for `slug`.
#[must_use]
pub(crate) fn tab_module_tokens(slug: &str) -> &'static [&'static str] {
    tab_descriptor_by_slug(slug).map_or(&[], |desc| desc.module_tokens)
}

/// Returns the static `traceability.toml` paper tokens registered on the tab for `slug`.
#[must_use]
pub(crate) fn tab_paper_tokens(slug: &str) -> &'static [&'static str] {
    tab_descriptor_by_slug(slug).map_or(&[], |desc| desc.paper_tokens)
}

/// Looks up a registered [`ToolMetadata`] descriptor by canonical `ToolMetadata::id`.
#[must_use]
pub(crate) fn tool_descriptor_by_id(tool_id: &str) -> Option<&'static ToolMetadata> {
    let trimmed = tool_id.trim();
    let index = tool_metadata_index();
    index.get(trimmed).copied().or_else(|| {
        index
            .iter()
            .find_map(|(&id, &meta)| id.eq_ignore_ascii_case(trimmed).then_some(meta))
    })
}
