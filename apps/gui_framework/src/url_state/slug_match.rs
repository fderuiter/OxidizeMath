//! Slug normalization and alias matching helpers for shareable URL codecs.

#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
fn normalize_slug_tokens(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    if out.ends_with('_') {
        out.pop();
    }
    out
}

/// Returns true if `requested` matches a tab's canonical `url_slug`, display `tab_name`, or `legacy_aliases`.
#[must_use]
pub fn matches_tab_slug(requested: &str, canonical_slug: &str, tab_name: &str) -> bool {
    let req = normalize_slug_tokens(requested);
    if req.is_empty() {
        return false;
    }
    req == normalize_slug_tokens(canonical_slug)
        || req == normalize_slug_tokens(tab_name)
        || crate::tab_metadata::tab_descriptor_by_slug(canonical_slug).is_some_and(|desc| {
            desc.legacy_aliases
                .iter()
                .any(|alias| normalize_slug_tokens(alias) == req)
        })
}
