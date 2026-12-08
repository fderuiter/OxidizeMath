// [cite:engine_symbolic]
//! Internal symbol-table, error-mapping, and CSE bytecode lowering helpers for [`super::bridge`].

use super::arena_dag::ArenaDag;
use super::node::{DagFunc1, DagFunc2, DagOp, MAX_DAG_DEPTH, NodeId};
use crate::error::SymbolicError;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use math_commons::ast::{
    BinaryOp, CompiledExpr, EvalError, Func, Instruction, MAX_COMPILED_INSTRUCTIONS,
    MAX_EVAL_DEPTH, UnaryOp,
};

pub(super) fn map_eval_error(err: EvalError) -> SymbolicError {
    match err {
        EvalError::InstructionLimitExceeded(max) | EvalError::OutputLimitExceeded(max) => {
            SymbolicError::CapacityExceeded {
                required: max.saturating_add(1),
                capacity: max,
            }
        }
        EvalError::RecursionLimitExceeded(limit) => SymbolicError::DepthLimitExceeded { limit },
        EvalError::WrongArgumentCount {
            expected, found, ..
        } => SymbolicError::DimensionMismatch {
            expected,
            actual: found,
        },
        EvalError::UnknownVariable(_) => SymbolicError::UnknownVariable { var_id: u16::MAX },
        EvalError::DomainError(_) => SymbolicError::UnsupportedOperation { op: "eval_domain" },
    }
}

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

pub(super) const fn unmap_func2(func: DagFunc2) -> Func {
    match func {
        DagFunc2::Min => Func::Min,
        DagFunc2::Max => Func::Max,
        DagFunc2::Atan2 => Func::Atan2,
    }
}

enum EmitFrame {
    Visit { id: NodeId, depth: usize },
    Emit(NodeId),
}

fn count_dag_refs(dag: &ArenaDag<'_>, root: NodeId) -> Vec<u32> {
    let mut refs = vec![0_u32; dag.len];
    let mut visited = vec![false; dag.len];
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if visited[id.index()] {
            continue;
        }
        visited[id.index()] = true;
        for child in dag.node_children(id).into_iter().flatten() {
            refs[child.index()] = refs[child.index()].saturating_add(1);
            if !visited[child.index()] {
                stack.push(child);
            }
        }
    }
    refs
}

fn node_instruction(op: DagOp) -> Instruction {
    match op {
        DagOp::Const(v) => Instruction::PushConst(v),
        DagOp::Var(slot) => Instruction::LoadVar(slot),
        DagOp::ImagUnit => Instruction::PushImagUnit,
        DagOp::Neg(_) => Instruction::Unary(UnaryOp::Neg),
        DagOp::Add(_, _) => Instruction::Binary(BinaryOp::Add),
        DagOp::Sub(_, _) => Instruction::Binary(BinaryOp::Sub),
        DagOp::Mul(_, _) => Instruction::Binary(BinaryOp::Mul),
        DagOp::Div(_, _) => Instruction::Binary(BinaryOp::Div),
        DagOp::Pow(_, _) => Instruction::Binary(BinaryOp::Pow),
        DagOp::Func1(f, _) => Instruction::Call(unmap_func1(f)),
        DagOp::Func2(f, _, _) => Instruction::Call(unmap_func2(f)),
        DagOp::Clamp(_, _, _) => Instruction::Call(Func::Clamp),
    }
}

pub(super) fn lower_dag_to_compiled_expr(
    dag: &ArenaDag<'_>,
    root: NodeId,
    var_names: Vec<String>,
    axis_count: usize,
) -> Result<CompiledExpr, SymbolicError> {
    if root.index() >= dag.len {
        return Err(SymbolicError::InvalidIndex {
            index: root.index(),
            len: dag.len,
        });
    }
    let refs = count_dag_refs(dag, root);
    let mut locals: Vec<Option<u16>> = vec![None; dag.len];
    let mut next_local = 0_u16;
    let mut insts = Vec::with_capacity(32);
    let mut work = vec![EmitFrame::Visit { id: root, depth: 0 }];

    while let Some(frame) = work.pop() {
        match frame {
            EmitFrame::Visit { id, depth } => {
                if let Some(slot) = locals[id.index()] {
                    push_checked_inst(&mut insts, Instruction::LoadLocal(slot))?;
                    continue;
                }
                if depth >= MAX_DAG_DEPTH {
                    return Err(SymbolicError::DepthLimitExceeded {
                        limit: MAX_DAG_DEPTH,
                    });
                }
                work.push(EmitFrame::Emit(id));
                let children = dag.node_children(id);
                for child in children.into_iter().rev().flatten() {
                    work.push(EmitFrame::Visit {
                        id: child,
                        depth: depth + 1,
                    });
                }
            }
            EmitFrame::Emit(id) => {
                let op = dag.decode_unchecked(id.index());
                push_checked_inst(&mut insts, node_instruction(op))?;
                let is_leaf = matches!(op, DagOp::Const(_) | DagOp::Var(_) | DagOp::ImagUnit);
                if !is_leaf
                    && refs[id.index()] > 1
                    && locals[id.index()].is_none()
                    && usize::from(next_local) < MAX_EVAL_DEPTH
                {
                    let slot = next_local;
                    next_local += 1;
                    locals[id.index()] = Some(slot);
                    push_checked_inst(&mut insts, Instruction::TeeLocal(slot))?;
                }
            }
        }
    }
    CompiledExpr::from_instructions(insts, var_names, axis_count).map_err(map_eval_error)
}

#[inline]
fn push_checked_inst(insts: &mut Vec<Instruction>, inst: Instruction) -> Result<(), SymbolicError> {
    if insts.len() >= MAX_COMPILED_INSTRUCTIONS {
        return Err(SymbolicError::CapacityExceeded {
            required: insts.len() + 1,
            capacity: MAX_COMPILED_INSTRUCTIONS,
        });
    }
    insts.push(inst);
    Ok(())
}
