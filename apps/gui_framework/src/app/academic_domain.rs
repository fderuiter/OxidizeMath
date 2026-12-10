#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

//! Academic domain grouping enum shared across `gui_framework`, `gui_workbench_*` crates,
//! and the `math_explorer_gui` navigation bar.

/// Academic domains used for categorizing simulation modules in the persistent top navigation bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AcademicDomain {
    Physics,
    PureMath,
    AppliedMath,
    Biology,
    Climate,
    Ai,
    ComputerScience,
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
        AcademicDomain::ComputerScience,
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
            AcademicDomain::ComputerScience => "Computer Science",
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
            AcademicDomain::ComputerScience => "● Computer Science",
        }
    }

    /// Parses an academic domain from string identifier or display name without heap allocation.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        match trimmed {
            "Pure Math" => return Some(AcademicDomain::PureMath),
            "Physics" => return Some(AcademicDomain::Physics),
            "Applied Math" => return Some(AcademicDomain::AppliedMath),
            "Biology" => return Some(AcademicDomain::Biology),
            "Climate" => return Some(AcademicDomain::Climate),
            "AI" => return Some(AcademicDomain::Ai),
            "Computer Science" => return Some(AcademicDomain::ComputerScience),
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
        } else if norm.clone().eq(*b"biology") || norm.clone().eq(*b"bio") {
            Some(AcademicDomain::Biology)
        } else if norm.clone().eq(*b"climate") {
            Some(AcademicDomain::Climate)
        } else if norm.clone().eq(*b"ai") || norm.clone().eq(*b"artificialintelligence") {
            Some(AcademicDomain::Ai)
        } else if norm.clone().eq(*b"cs") || norm.eq(*b"computerscience") {
            Some(AcademicDomain::ComputerScience)
        } else {
            None
        }
    }
}
