// [cite:engine_symbolic]
//! Internal symbol-table and operator-mapping helpers for [`super::bridge`].

use super::node::DagFunc1;
use crate::error::SymbolicError;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use math_commons::ast::Func;

pub(super) fn resolve_or_insert_var(
    var_names: &mut Vec<String>,
    name: &str,
) -> Result<u16, SymbolicError> {
    if let Some(pos) = var_names.iter().position(|s| s == name) {
        return u16::try_from(pos).map_err(|_| SymbolicError::CapacityExceeded {
            required: pos + 1,
            capacity: usize::from(u16::MAX),
        });
    }
    let idx = var_names.len();
    let slot = u16::try_from(idx).map_err(|_| SymbolicError::CapacityExceeded {
        required: idx + 1,
        capacity: usize::from(u16::MAX),
    })?;
    var_names.push(name.to_string());
    Ok(slot)
}

pub(super) fn lookup_universal_const(name: &str) -> Option<f64> {
    if name.eq_ignore_ascii_case("pi") {
        Some(core::f64::consts::PI)
    } else if name.eq_ignore_ascii_case("e") {
        Some(core::f64::consts::E)
    } else if name.eq_ignore_ascii_case("tau") {
        Some(core::f64::consts::TAU)
    } else {
        None
    }
}

pub(super) const fn map_func1(func: Func) -> Result<DagFunc1, SymbolicError> {
    match func {
        Func::Sin => Ok(DagFunc1::Sin),
        Func::Cos => Ok(DagFunc1::Cos),
        Func::Tan => Ok(DagFunc1::Tan),
        Func::Exp => Ok(DagFunc1::Exp),
        Func::Ln => Ok(DagFunc1::Ln),
        Func::Log10 => Ok(DagFunc1::Log10),
        Func::Sqrt => Ok(DagFunc1::Sqrt),
        Func::Abs => Ok(DagFunc1::Abs),
        Func::Sinh => Ok(DagFunc1::Sinh),
        Func::Cosh => Ok(DagFunc1::Cosh),
        Func::Tanh => Ok(DagFunc1::Tanh),
        Func::Asin => Ok(DagFunc1::Asin),
        Func::Acos => Ok(DagFunc1::Acos),
        Func::Atan => Ok(DagFunc1::Atan),
        Func::Step => Ok(DagFunc1::Step),
        Func::Rect => Ok(DagFunc1::Rect),
        Func::Min | Func::Max | Func::Clamp | Func::Atan2 => {
            Err(SymbolicError::UnsupportedOperation { op: "func1" })
        }
    }
}

pub(super) const fn unmap_func1(func: DagFunc1) -> Func {
    match func {
        DagFunc1::Sin => Func::Sin,
        DagFunc1::Cos => Func::Cos,
        DagFunc1::Tan => Func::Tan,
        DagFunc1::Exp => Func::Exp,
        DagFunc1::Ln => Func::Ln,
        DagFunc1::Log10 => Func::Log10,
        DagFunc1::Sqrt => Func::Sqrt,
        DagFunc1::Abs => Func::Abs,
        DagFunc1::Sinh => Func::Sinh,
        DagFunc1::Cosh => Func::Cosh,
        DagFunc1::Tanh => Func::Tanh,
        DagFunc1::Asin => Func::Asin,
        DagFunc1::Acos => Func::Acos,
        DagFunc1::Atan => Func::Atan,
        DagFunc1::Step => Func::Step,
        DagFunc1::Rect => Func::Rect,
    }
}
