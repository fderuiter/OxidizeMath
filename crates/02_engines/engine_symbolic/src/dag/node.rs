// [cite:engine_symbolic]
//! Compact node identifiers and algebraic operator tags for [`super::ArenaDag`].

/// Maximum iterative traversal stack depth for `#![no_std]` DAG evaluation and differentiation.
pub const MAX_DAG_DEPTH: usize = 128;

/// Maximum flattened product arity used during commutative multiplication canonicalization.
pub(crate) const MAX_PRODUCT_FACTORS: usize = 8;

/// Handle indexing a canonicalized expression node inside an [`super::ArenaDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeId(pub u32);

impl NodeId {
    /// Sentinel value representing an empty slot.
    pub const INVALID: Self = Self(u32::MAX);

    /// Returns the zero-based slot index inside the parent [`super::ArenaDag`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Single-argument elementary functions supported by [`super::ArenaDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum DagFunc1 {
    /// Sine $\sin(u)$.
    Sin = 1,
    /// Cosine $\cos(u)$.
    Cos = 2,
    /// Tangent $\tan(u)$.
    Tan = 3,
    /// Natural exponential $e^u$.
    Exp = 4,
    /// Natural logarithm $\ln(u)$.
    Ln = 5,
    /// Base-10 logarithm $\log_{10}(u)$.
    Log10 = 6,
    /// Principal square root $\sqrt{u}$.
    Sqrt = 7,
    /// Absolute value $|u|$.
    Abs = 8,
    /// Hyperbolic sine $\sinh(u)$.
    Sinh = 9,
    /// Hyperbolic cosine $\cosh(u)$.
    Cosh = 10,
    /// Hyperbolic tangent $\tanh(u)$.
    Tanh = 11,
    /// Inverse sine $\arcsin(u)$.
    Asin = 12,
    /// Inverse cosine $\arccos(u)$.
    Acos = 13,
    /// Inverse tangent $\arctan(u)$.
    Atan = 14,
    /// Heaviside unit step $\theta(u)$.
    Step = 15,
    /// Unit boxcar pulse $\operatorname{rect}(u)$.
    Rect = 16,
}

impl DagFunc1 {
    pub(crate) const fn from_u8(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Sin),
            2 => Some(Self::Cos),
            3 => Some(Self::Tan),
            4 => Some(Self::Exp),
            5 => Some(Self::Ln),
            6 => Some(Self::Log10),
            7 => Some(Self::Sqrt),
            8 => Some(Self::Abs),
            9 => Some(Self::Sinh),
            10 => Some(Self::Cosh),
            11 => Some(Self::Tanh),
            12 => Some(Self::Asin),
            13 => Some(Self::Acos),
            14 => Some(Self::Atan),
            15 => Some(Self::Step),
            16 => Some(Self::Rect),
            _ => None,
        }
    }

    /// Evaluates this unary function on `x` using deterministic `libm` kernels.
    #[inline]
    #[must_use]
    pub fn eval_f64(self, x: f64) -> f64 {
        match self {
            Self::Sin => libm::sin(x),
            Self::Cos => libm::cos(x),
            Self::Tan => libm::tan(x),
            Self::Exp => libm::exp(x),
            Self::Ln => libm::log(x),
            Self::Log10 => libm::log10(x),
            Self::Sqrt => libm::sqrt(x),
            Self::Abs => libm::fabs(x),
            Self::Sinh => libm::sinh(x),
            Self::Cosh => libm::cosh(x),
            Self::Tanh => libm::tanh(x),
            Self::Asin => libm::asin(x),
            Self::Acos => libm::acos(x),
            Self::Atan => libm::atan(x),
            Self::Step => {
                if x.is_nan() {
                    f64::NAN
                } else if x >= 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Rect => {
                if x.is_nan() {
                    f64::NAN
                } else if libm::fabs(x) <= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Two-argument built-in functions supported by [`super::ArenaDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum DagFunc2 {
    /// Pairwise minimum $\min(a, b)$.
    Min = 1,
    /// Pairwise maximum $\max(a, b)$.
    Max = 2,
    /// Four-quadrant inverse tangent $\operatorname{atan2}(y, x)$.
    Atan2 = 3,
}

impl DagFunc2 {
    pub(crate) const fn from_u8(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Min),
            2 => Some(Self::Max),
            3 => Some(Self::Atan2),
            _ => None,
        }
    }

    /// Evaluates this binary function on `(a, b)` using deterministic `libm` kernels.
    #[inline]
    #[must_use]
    pub fn eval_f64(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Min => {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    libm::fmin(a, b)
                }
            }
            Self::Max => {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    libm::fmax(a, b)
                }
            }
            Self::Atan2 => libm::atan2(a, b),
        }
    }
}

/// Decoded algebraic operation stored at a [`NodeId`] in [`super::ArenaDag`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DagOp {
    /// Literal IEEE-754 constant (`-0.0` normalized to `+0.0`).
    Const(f64),
    /// Indexed variable or parameter slot.
    Var(u16),
    /// Imaginary unit $i$ (`0 + 1i` in complex expressions).
    ImagUnit,
    /// Unary negation $-a$.
    Neg(NodeId),
    /// Commutative addition $a + b$.
    Add(NodeId, NodeId),
    /// Binary subtraction $a - b$.
    Sub(NodeId, NodeId),
    /// Commutative multiplication $a \cdot b$.
    Mul(NodeId, NodeId),
    /// Binary division $a / b$.
    Div(NodeId, NodeId),
    /// Exponentiation $a^b$.
    Pow(NodeId, NodeId),
    /// Unary elementary function application.
    Func1(DagFunc1, NodeId),
    /// Binary function application.
    Func2(DagFunc2, NodeId, NodeId),
    /// Three-argument clamping $\operatorname{clamp}(x, \text{lo}, \text{hi})$.
    Clamp(NodeId, NodeId, NodeId),
}

pub(crate) const TAG_CONST: u8 = 1;
pub(crate) const TAG_VAR: u8 = 2;
pub(crate) const TAG_IMAG: u8 = 3;
pub(crate) const TAG_NEG: u8 = 4;
pub(crate) const TAG_ADD: u8 = 5;
pub(crate) const TAG_SUB: u8 = 6;
pub(crate) const TAG_MUL: u8 = 7;
pub(crate) const TAG_DIV: u8 = 8;
pub(crate) const TAG_POW: u8 = 9;
pub(crate) const TAG_FUNC1: u8 = 10;
pub(crate) const TAG_FUNC2: u8 = 11;
pub(crate) const TAG_CLAMP: u8 = 12;

/// Normalizes `-0.0` to `+0.0` before converting `val` to canonical `u64` bits.
#[inline]
#[must_use]
pub(crate) fn canonical_f64_bits(val: f64) -> u64 {
    if val == 0.0 {
        0.0_f64.to_bits()
    } else {
        val.to_bits()
    }
}
