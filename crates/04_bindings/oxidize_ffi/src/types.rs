//! C-compatible ABI types (`#[repr(C)]` slice views, `#[repr(i32)]` status codes, and stack diagnostic buffer).
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_graph]
// [cite:engine_pde]

use core::ffi::c_char;
use oxidizemath::engine_opt::fit::FitModel;
use oxidizemath::engine_pde::BoundaryCondition;

/// Structured status codes returned by all `oxidize_ffi` C ABI entrypoints.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OxidizeStatus {
    /// Operation completed successfully.
    Ok = 0,
    /// A required input or output pointer was null.
    NullPointer = 1,
    /// A pointer did not meet the required scalar alignment.
    MisalignedPointer = 2,
    /// Matrix, vector, or grid dimensions did not conform to the operation.
    InvalidDimension = 3,
    /// One or more input scalars were `NaN` or infinite.
    NonFiniteInput = 4,
    /// Matrix was numerically singular or rank-deficient.
    SingularMatrix = 5,
    /// Matrix was asymmetric or not symmetric positive-definite.
    NotPositiveDefinite = 6,
    /// A scalar solver parameter (such as step size, diffusivity, or model tag) was invalid.
    InvalidParameter = 7,
    /// An iterative solver failed to converge within its iteration budget.
    ConvergenceFailure = 8,
    /// A caller-supplied buffer was smaller than required.
    BufferTooSmall = 9,
    /// Unclassified internal domain or runtime error.
    InternalError = 99,
}

/// Canonical curve-fitting model selector matching `engine_opt::fit::FitModel`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OxidizeFitModel {
    /// Degree-1 polynomial ($y = c_0 + c_1 x$).
    Linear = 0,
    /// Degree-2 polynomial ($y = c_0 + c_1 x + c_2 x^2$).
    Quadratic = 1,
    /// Degree-3 polynomial.
    Cubic = 2,
    /// Degree-4 polynomial.
    Quartic = 3,
    /// Exponential ($y = a e^{b x}$).
    Exponential = 4,
    /// Power-law ($y = a x^b$).
    PowerLaw = 5,
    /// Logarithmic ($y = a + b \ln x$).
    Logarithmic = 6,
    /// 3-parameter logistic curve.
    Logistic = 7,
    /// 4-parameter sinusoidal curve.
    Sinusoidal = 8,
}

impl TryFrom<i32> for OxidizeFitModel {
    type Error = OxidizeStatus;

    fn try_from(tag: i32) -> Result<Self, Self::Error> {
        match tag {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Quadratic),
            2 => Ok(Self::Cubic),
            3 => Ok(Self::Quartic),
            4 => Ok(Self::Exponential),
            5 => Ok(Self::PowerLaw),
            6 => Ok(Self::Logarithmic),
            7 => Ok(Self::Logistic),
            8 => Ok(Self::Sinusoidal),
            _ => Err(OxidizeStatus::InvalidParameter),
        }
    }
}

impl OxidizeFitModel {
    /// Converts this C ABI enum tag into [`FitModel`].
    #[must_use]
    pub const fn into_engine(self) -> FitModel {
        match self {
            Self::Linear => FitModel::Linear,
            Self::Quadratic => FitModel::Quadratic,
            Self::Cubic => FitModel::Cubic,
            Self::Quartic => FitModel::Quartic,
            Self::Exponential => FitModel::Exponential,
            Self::PowerLaw => FitModel::PowerLaw,
            Self::Logarithmic => FitModel::Logarithmic,
            Self::Logistic => FitModel::Logistic,
            Self::Sinusoidal => FitModel::Sinusoidal,
        }
    }
}

/// 1D PDE boundary condition tag matching `engine_pde::BoundaryCondition`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OxidizeBoundaryCondition {
    /// Periodic wrap-around boundary.
    Periodic = 0,
    /// Zero-flux Neumann boundary.
    Neumann = 1,
    /// Fixed-value Dirichlet boundary (using `dirichlet_value`).
    Dirichlet = 2,
}

impl TryFrom<i32> for OxidizeBoundaryCondition {
    type Error = OxidizeStatus;

    fn try_from(tag: i32) -> Result<Self, Self::Error> {
        match tag {
            0 => Ok(Self::Periodic),
            1 => Ok(Self::Neumann),
            2 => Ok(Self::Dirichlet),
            _ => Err(OxidizeStatus::InvalidParameter),
        }
    }
}

impl OxidizeBoundaryCondition {
    /// Converts this C ABI boundary tag and optional Dirichlet value into [`BoundaryCondition`].
    #[must_use]
    pub const fn into_engine(self, dirichlet_value: f64) -> BoundaryCondition {
        match self {
            Self::Periodic => BoundaryCondition::Periodic,
            Self::Neumann => BoundaryCondition::Neumann,
            Self::Dirichlet => BoundaryCondition::Dirichlet(dirichlet_value),
        }
    }
}

/// Immutable C ABI view over a contiguous `double` (`f64`) buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeSliceF64 {
    /// Pointer to the first `f64` element (must be non-null and 8-byte aligned when `len > 0`).
    pub ptr: *const f64,
    /// Number of `f64` elements.
    pub len: usize,
}

/// Mutable C ABI view over a contiguous `double` (`f64`) buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeMutSliceF64 {
    /// Pointer to the first `f64` element (must be non-null and 8-byte aligned when `len > 0`).
    pub ptr: *mut f64,
    /// Number of `f64` elements.
    pub len: usize,
}

/// Immutable C ABI view over a contiguous `float` (`f32`) buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeSliceF32 {
    /// Pointer to the first `f32` element (must be non-null and 4-byte aligned when `len > 0`).
    pub ptr: *const f32,
    /// Number of `f32` elements.
    pub len: usize,
}

/// Mutable C ABI view over a contiguous `float` (`f32`) buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeMutSliceF32 {
    /// Pointer to the first `f32` element (must be non-null and 4-byte aligned when `len > 0`).
    pub ptr: *mut f32,
    /// Number of `f32` elements.
    pub len: usize,
}

/// Immutable C ABI view over a contiguous `size_t` (`usize`) index buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeSliceUsize {
    /// Pointer to the first `usize` element (must be non-null and `usize`-aligned when `len > 0`).
    pub ptr: *const usize,
    /// Number of `usize` elements.
    pub len: usize,
}

/// Mutable C ABI view over a contiguous `size_t` (`usize`) index buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeMutSliceUsize {
    /// Pointer to the first `usize` element (must be non-null and `usize`-aligned when `len > 0`).
    pub ptr: *mut usize,
    /// Number of `usize` elements.
    pub len: usize,
}

/// C ABI result structure populated by `oxidize_opt_fit_model_f64`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OxidizeFitResult {
    /// Fitted model coefficients (first `coeff_len` entries are valid, up to 5).
    pub coeffs: [f64; 5],
    /// Number of active coefficients in `coeffs`.
    pub coeff_len: usize,
    /// Coefficient of determination ($R^2$).
    pub r_squared: f64,
    /// Root-mean-square error in fit space.
    pub rmse: f64,
    /// Polynomial degree (`1..=4`) or `0` for nonlinear models.
    pub degree: usize,
    /// Number of valid observations used in the fit.
    pub valid_points: usize,
}

/// C ABI result structure populated by `oxidize_battery_calibrate_csv`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OxidizeBatteryFitResult {
    /// Number of empirical CSV checkup rows parsed.
    pub row_count: usize,
    /// Fitted cycle life to 70% SOH (`N70`).
    pub fitted_n70_cycles: f64,
    /// Fitted power-law aging exponent `z`.
    pub fitted_exponent_z: f64,
    /// Root-mean-square residual of the capacity-fade fit.
    pub rmse: f64,
}

/// C ABI result structure populated by `oxidize_actuarial_mack_chain_ladder_csv`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct OxidizeLossTriangleResult {
    /// Number of origin years in the parsed loss triangle.
    pub origin_years: usize,
    /// Mack Chain-Ladder total paid losses.
    pub total_paid: f64,
    /// Mack Chain-Ladder total IBNR reserve.
    pub total_ibnr: f64,
    /// Mack Chain-Ladder total ultimate losses.
    pub total_ultimate: f64,
}

/// Stack-allocated C ABI diagnostic buffer populated on solver errors without heap allocation.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OxidizeDiagnosticBuffer {
    /// Structured status code matching the return value.
    pub status: OxidizeStatus,
    /// Severity level (`0 = Info`, `1 = Warning`, `2 = Error`, `3 = Fatal`).
    pub severity: i32,
    /// Number of diagnostic fields visited.
    pub field_count: usize,
    /// NUL-terminated static error type identifier.
    pub error_type: [c_char; 64],
    /// NUL-terminated diagnostic code (when available).
    pub code: [c_char; 32],
    /// NUL-terminated human-readable error message.
    pub message: [c_char; 256],
    /// NUL-terminated semicolon-delimited `key=value` diagnostic metadata pairs.
    pub fields: [c_char; 256],
}

impl Default for OxidizeDiagnosticBuffer {
    fn default() -> Self {
        Self {
            status: OxidizeStatus::Ok,
            severity: 0,
            field_count: 0,
            error_type: [0; 64],
            code: [0; 32],
            message: [0; 256],
            fields: [0; 256],
        }
    }
}
