//! Academic domain classification for GUI navigation and tab metadata.

/// Academic domains used for categorizing simulation modules in the persistent top navigation bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AcademicDomain {
    /// Physics simulations.
    Physics,
    /// Pure mathematics explorers.
    PureMath,
    /// Applied mathematics, finance, medicine, engineering, and OR.
    AppliedMath,
    /// Biology, epidemiology, and neuroscience.
    Biology,
    /// Climate and earth-system modeling.
    Climate,
    /// Artificial intelligence and machine learning.
    Ai,
}

impl AcademicDomain {
    /// Ordered list of all academic domains.
    pub const ALL: &'static [AcademicDomain] = &[
        AcademicDomain::Physics,
        AcademicDomain::PureMath,
        AcademicDomain::AppliedMath,
        AcademicDomain::Biology,
        AcademicDomain::Climate,
        AcademicDomain::Ai,
    ];

    /// Returns the human-readable display name for the academic domain.
    pub fn name(&self) -> &'static str {
        match self {
            AcademicDomain::PureMath => "Pure Math",
            AcademicDomain::Physics => "Physics",
            AcademicDomain::AppliedMath => "Applied Math",
            AcademicDomain::Biology => "Biology",
            AcademicDomain::Climate => "Climate",
            AcademicDomain::Ai => "AI",
        }
    }

    /// Returns the display name prefixed with an active selection indicator.
    pub const fn active_name(&self) -> &'static str {
        match self {
            AcademicDomain::PureMath => "● Pure Math",
            AcademicDomain::Physics => "● Physics",
            AcademicDomain::AppliedMath => "● Applied Math",
            AcademicDomain::Biology => "● Biology",
            AcademicDomain::Climate => "● Climate",
            AcademicDomain::Ai => "● AI",
        }
    }

    /// Parses an academic domain from string identifier or display name without heap allocation.
    pub fn parse(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        match trimmed {
            "Pure Math" => return Some(AcademicDomain::PureMath),
            "Physics" => return Some(AcademicDomain::Physics),
            "Applied Math" => return Some(AcademicDomain::AppliedMath),
            "Biology" => return Some(AcademicDomain::Biology),
            "Climate" => return Some(AcademicDomain::Climate),
            "AI" => return Some(AcademicDomain::Ai),
            _ => {}
        }
        let norm = trimmed
            .bytes()
            .filter(|b| !matches!(b, b' ' | b'_' | b'&' | b'-'))
            .map(|b| b.to_ascii_lowercase());
        if norm.clone().eq(*b"puremath") || norm.clone().eq(*b"pure") {
            Some(AcademicDomain::PureMath)
        } else if norm.clone().eq(*b"physics") {
            Some(AcademicDomain::Physics)
        } else if norm.clone().eq(*b"appliedmath") || norm.clone().eq(*b"applied") {
            Some(AcademicDomain::AppliedMath)
        } else if norm.clone().eq(*b"biology") {
            Some(AcademicDomain::Biology)
        } else if norm.clone().eq(*b"climate") {
            Some(AcademicDomain::Climate)
        } else if norm.clone().eq(*b"ai") || norm.eq(*b"artificialintelligence") {
            Some(AcademicDomain::Ai)
        } else {
            None
        }
    }
}
