//! Zero-allocation stack [`math_diagnostics::DiagnosticVisitor`] populating [`crate::OxidizeDiagnosticBuffer`].
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_graph]
// [cite:engine_pde]
// [cite:math_commons]

use crate::types::{OxidizeDiagnosticBuffer, OxidizeStatus};
use core::ffi::c_char;
use core::fmt::{self, Write};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use oxidizemath::error::{
    CsrError, DiffeqError, Error, FitError, GraphError, LinalgError, PdeError,
};

struct FixedCStringWriter<'a, const N: usize> {
    buf: &'a mut [c_char; N],
    pos: usize,
}

impl<'a, const N: usize> FixedCStringWriter<'a, N> {
    fn new(buf: &'a mut [c_char; N]) -> Self {
        buf.fill(0);
        Self { buf, pos: 0 }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        let cap = N.saturating_sub(1);
        for &b in bytes {
            if self.pos >= cap {
                break;
            }
            let sanitized = if b == 0 { b' ' } else { b };
            self.buf[self.pos] = sanitized as c_char;
            self.pos += 1;
        }
        if N > 0 {
            self.buf[self.pos.min(cap)] = 0;
        }
    }
}

impl<const N: usize> Write for FixedCStringWriter<'_, N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_bytes(s.as_bytes());
        Ok(())
    }
}

fn write_str_to_buf<const N: usize>(buf: &mut [c_char; N], s: &str) {
    let mut writer = FixedCStringWriter::new(buf);
    let _ = writer.write_str(s);
}

fn severity_to_i32(severity: Severity) -> i32 {
    match severity {
        Severity::Info => 0,
        Severity::Warning => 1,
        Severity::Error => 2,
        Severity::Fatal => 3,
    }
}

/// Maps an [`oxidizemath::error::Error`] to a deterministic [`OxidizeStatus`] code.
#[must_use]
pub fn map_error_to_status(err: &Error) -> OxidizeStatus {
    match err {
        Error::Linalg(inner) => match inner {
            LinalgError::DimensionMismatch => OxidizeStatus::InvalidDimension,
            LinalgError::WorkspaceTooSmall { .. } => OxidizeStatus::BufferTooSmall,
            LinalgError::InvalidInput => OxidizeStatus::NonFiniteInput,
            LinalgError::SingularMatrix => OxidizeStatus::SingularMatrix,
            LinalgError::NotPositiveDefinite => OxidizeStatus::NotPositiveDefinite,
            LinalgError::NonConvergence => OxidizeStatus::ConvergenceFailure,
        },
        Error::Fit(inner) => match inner {
            FitError::InsufficientPoints { .. } | FitError::InvalidDomain { .. } => {
                OxidizeStatus::InvalidParameter
            }
            _ => OxidizeStatus::ConvergenceFailure,
        },
        Error::Diffeq(inner) => match inner {
            DiffeqError::BufferTooSmall { .. } => OxidizeStatus::BufferTooSmall,
            DiffeqError::InvalidStepSize | DiffeqError::InvalidParameter { .. } => {
                OxidizeStatus::InvalidParameter
            }
            DiffeqError::ConvergenceFailed { .. } | DiffeqError::StepRejected => {
                OxidizeStatus::ConvergenceFailure
            }
            _ => OxidizeStatus::InternalError,
        },
        Error::Pde(inner) => match inner {
            PdeError::InvalidGridDimension { .. } | PdeError::NonRadix2Dimension { .. } => {
                OxidizeStatus::InvalidDimension
            }
            PdeError::BufferTooSmall { .. } => OxidizeStatus::BufferTooSmall,
            PdeError::InvalidParameter { .. } => OxidizeStatus::InvalidParameter,
            PdeError::ConvergenceFailed { .. } => OxidizeStatus::ConvergenceFailure,
            _ => OxidizeStatus::InternalError,
        },
        Error::Graph(inner) => match inner {
            GraphError::InvalidCsr(CsrError::NonFiniteValue) => OxidizeStatus::NonFiniteInput,
            GraphError::InvalidCsr(_) | GraphError::DimensionMismatch { .. } => {
                OxidizeStatus::InvalidDimension
            }
            GraphError::InsufficientWorkspace(_) | GraphError::InsufficientOutput { .. } => {
                OxidizeStatus::BufferTooSmall
            }
            GraphError::InvalidVertex { .. }
            | GraphError::NegativeWeight { .. }
            | GraphError::NegativeCycle
            | GraphError::CycleDetected
            | GraphError::InvalidParameter { .. } => OxidizeStatus::InvalidParameter,
            GraphError::NumericalInstability { .. } => OxidizeStatus::NonFiniteInput,
            GraphError::ConvergenceFailure { .. } => OxidizeStatus::ConvergenceFailure,
        },
        _ => OxidizeStatus::InternalError,
    }
}

struct StackDiagnosticVisitor<'a> {
    out: &'a mut OxidizeDiagnosticBuffer,
    fields_pos: usize,
}

impl<'a> StackDiagnosticVisitor<'a> {
    fn new(out: &'a mut OxidizeDiagnosticBuffer) -> Self {
        Self { out, fields_pos: 0 }
    }

    fn append_field(&mut self, key: &str, value: &dyn fmt::Display) {
        self.out.field_count += 1;
        let cap = self.out.fields.len().saturating_sub(1);
        if self.fields_pos >= cap {
            return;
        }
        let mut writer = FixedCStringWriter {
            buf: &mut self.out.fields,
            pos: self.fields_pos,
        };
        if writer.pos > 0 {
            let _ = writer.write_str("; ");
        }
        let _ = write!(writer, "{key}={value}");
        self.fields_pos = writer.pos;
    }
}

impl DiagnosticVisitor for StackDiagnosticVisitor<'_> {
    fn record_str(&mut self, key: &str, value: &str) {
        if key == "error_type" {
            write_str_to_buf(&mut self.out.error_type, value);
        } else if key == "code" {
            write_str_to_buf(&mut self.out.code, value);
        }
        self.append_field(key, &value);
    }

    fn record_display(&mut self, key: &str, value: &dyn fmt::Display) {
        if key == "description" {
            let mut writer = FixedCStringWriter::new(&mut self.out.message);
            let _ = write!(writer, "{value}");
        }
        self.append_field(key, value);
    }
}

/// Populates a caller-provided [`OxidizeDiagnosticBuffer`] from a [`Diagnostic`] error on the stack.
pub fn populate_diagnostic(out: &mut OxidizeDiagnosticBuffer, err: &Error) -> OxidizeStatus {
    let status = map_error_to_status(err);
    *out = OxidizeDiagnosticBuffer::default();
    out.status = status;
    out.severity = severity_to_i32(err.severity());
    let mut visitor = StackDiagnosticVisitor::new(out);
    err.visit_fields(&mut visitor);
    if out.message[0] == 0 {
        let mut writer = FixedCStringWriter::new(&mut out.message);
        let _ = write!(writer, "{err}");
    }
    status
}

/// Populates a caller-provided [`OxidizeDiagnosticBuffer`] from a boundary validation failure.
pub fn populate_boundary_error(
    out: &mut OxidizeDiagnosticBuffer,
    status: OxidizeStatus,
    error_type: &str,
    code: &str,
    message: &str,
) -> OxidizeStatus {
    *out = OxidizeDiagnosticBuffer::default();
    out.status = status;
    out.severity = severity_to_i32(Severity::Error);
    out.field_count = 3;
    write_str_to_buf(&mut out.error_type, error_type);
    write_str_to_buf(&mut out.code, code);
    write_str_to_buf(&mut out.message, message);
    let mut writer = FixedCStringWriter::new(&mut out.fields);
    let _ = write!(
        writer,
        "error_type={error_type}; code={code}; message={message}"
    );
    status
}
