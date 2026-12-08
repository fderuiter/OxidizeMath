//! Neo-Riemannian Tonnetz triadic transformations (`P`, `L`, `R`).

/// Quality of a consonant triad on the neo-Riemannian Tonnetz.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TriadMode {
    /// Major triad $(r, r + 4, r + 7) \pmod{12}$.
    Major,
    /// Minor triad $(r, r + 3, r + 7) \pmod{12}$.
    Minor,
}

/// A major or minor triad represented by its pitch-class root in $\mathbb{Z}_{12}$
/// (`0 = C, 1 = C#, ..., 11 = B`) and mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Triad {
    /// Pitch-class root reduced modulo 12.
    pub root: u8,
    /// Major or minor mode.
    pub mode: TriadMode,
}

/// Fundamental neo-Riemannian involutions acting on the 24 consonant triads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TonnetzOp {
    /// Parallel (`P`): preserves the root and fifth, shifts the third by 1 semitone.
    P,
    /// Leading-tone exchange (`L`): preserves the minor third, shifts the remaining pitch by 1 semitone.
    L,
    /// Relative (`R`): preserves the major third, shifts the remaining pitch by 2 semitones.
    R,
}

impl Triad {
    /// Constructs a triad with root reduced modulo 12.
    #[must_use]
    pub const fn new(root: u8, mode: TriadMode) -> Self {
        Self {
            root: root % 12,
            mode,
        }
    }

    /// Returns the three pitch classes `[root, third, fifth]` modulo 12.
    #[must_use]
    pub const fn pitch_classes(self) -> [u8; 3] {
        let third_offset = match self.mode {
            TriadMode::Major => 4,
            TriadMode::Minor => 3,
        };
        [
            self.root,
            (self.root + third_offset) % 12,
            (self.root + 7) % 12,
        ]
    }

    /// Applies the Parallel (`P`) involution:
    /// $P(r, M) = (r, m)$, $P(r, m) = (r, M)$.
    #[must_use]
    pub const fn parallel(self) -> Self {
        match self.mode {
            TriadMode::Major => Self::new(self.root, TriadMode::Minor),
            TriadMode::Minor => Self::new(self.root, TriadMode::Major),
        }
    }

    /// Applies the Leading-tone exchange (`L`) involution:
    /// $L(r, M) = (r + 4, m)$, $L(r, m) = (r + 8, M) \pmod{12}$.
    #[must_use]
    pub const fn leading_tone(self) -> Self {
        match self.mode {
            TriadMode::Major => Self::new(self.root + 4, TriadMode::Minor),
            TriadMode::Minor => Self::new(self.root + 8, TriadMode::Major),
        }
    }

    /// Applies the Relative (`R`) involution:
    /// $R(r, M) = (r + 9, m)$, $R(r, m) = (r + 3, M) \pmod{12}$.
    #[must_use]
    pub const fn relative(self) -> Self {
        match self.mode {
            TriadMode::Major => Self::new(self.root + 9, TriadMode::Minor),
            TriadMode::Minor => Self::new(self.root + 3, TriadMode::Major),
        }
    }

    /// Applies a single neo-Riemannian operator (`P`, `L`, or `R`).
    #[must_use]
    pub const fn apply(self, op: TonnetzOp) -> Self {
        match op {
            TonnetzOp::P => self.parallel(),
            TonnetzOp::L => self.leading_tone(),
            TonnetzOp::R => self.relative(),
        }
    }
}

/// Applies a sequence of neo-Riemannian Tonnetz operators left-to-right.
///
/// # Mathematical Formulation
///
/// Given $T_0$ and operators $(g_1, \dots, g_k) \in \{P, L, R\}^k$, evaluates
/// $T_k = g_k(\cdots g_1(T_0)\cdots)$. The operators generate the dihedral
/// group $D_{12}$ of order 24 acting simply transitively on the 24 consonant triads.
///
/// # Complexity & Allocation
///
/// $O(k)$ time, zero heap allocations.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::{
///     apply_sequence, TonnetzOp, Triad, TriadMode,
/// };
///
/// let c_maj = Triad::new(0, TriadMode::Major);
/// // Hexatonic cycle (P L)^3 returns to C major.
/// let cycle = [
///     TonnetzOp::P, TonnetzOp::L,
///     TonnetzOp::P, TonnetzOp::L,
///     TonnetzOp::P, TonnetzOp::L,
/// ];
/// assert_eq!(apply_sequence(c_maj, &cycle), c_maj);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn apply_sequence(mut triad: Triad, ops: &[TonnetzOp]) -> Triad {
    for &op in ops {
        triad = triad.apply(op);
    }
    triad
}
