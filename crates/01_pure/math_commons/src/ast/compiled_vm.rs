//! Stack-machine bytecode validator and zero-allocation evaluator for [`CompiledExpr`].
// [cite:math_commons]

use super::super::eval::{
    EvalError, EvalScalar, MAX_EVAL_DEPTH, eval_binop, eval_func, eval_unary,
};
use super::super::limits::MAX_COMPILED_INSTRUCTIONS;
use super::Instruction;

/// Maximum local CSE register slots addressable by [`Instruction::TeeLocal`] and [`Instruction::LoadLocal`].
pub(super) const MAX_COMPILED_LOCALS: usize = MAX_EVAL_DEPTH;

pub(super) fn verify_stack_depth(instructions: &[Instruction]) -> Result<(), EvalError> {
    if instructions.is_empty() {
        return Err(EvalError::DomainError("Empty instruction stream".into()));
    }
    if instructions.len() > MAX_COMPILED_INSTRUCTIONS {
        return Err(EvalError::InstructionLimitExceeded(
            MAX_COMPILED_INSTRUCTIONS,
        ));
    }
    let mut sp = 0usize;
    let mut local_init = [false; MAX_COMPILED_LOCALS];
    for &inst in instructions {
        sp = verify_instruction_stack(inst, sp, &mut local_init)?;
    }
    if sp != 1 {
        return Err(EvalError::DomainError(
            "Bytecode must leave exactly one value on the stack".into(),
        ));
    }
    Ok(())
}

pub(super) fn verify_bytecode(
    instructions: &[Instruction],
    var_count: usize,
    axis_count: usize,
) -> Result<(), EvalError> {
    if axis_count > var_count {
        return Err(EvalError::DomainError(
            "axis_count exceeds var_names length".into(),
        ));
    }
    if var_count > usize::from(u16::MAX) {
        return Err(EvalError::DomainError(
            "var_names exceeds u16 slot capacity".into(),
        ));
    }
    verify_stack_depth(instructions)?;
    for &inst in instructions {
        if let Instruction::LoadVar(slot) = inst
            && usize::from(slot) >= var_count
        {
            return Err(EvalError::DomainError(
                "LoadVar slot out of bounds for var_names".into(),
            ));
        }
    }
    Ok(())
}

fn verify_instruction_stack(
    inst: Instruction,
    sp: usize,
    local_init: &mut [bool; MAX_COMPILED_LOCALS],
) -> Result<usize, EvalError> {
    match inst {
        Instruction::PushConst(_) | Instruction::PushImagUnit | Instruction::LoadVar(_) => {
            let next = sp + 1;
            if next > MAX_EVAL_DEPTH {
                return Err(EvalError::RecursionLimitExceeded(MAX_EVAL_DEPTH));
            }
            Ok(next)
        }
        Instruction::TeeLocal(slot) => {
            if sp < 1 {
                return Err(EvalError::DomainError("Stack underflow".into()));
            }
            let idx = usize::from(slot);
            if idx >= MAX_COMPILED_LOCALS {
                return Err(EvalError::DomainError("Local slot out of bounds".into()));
            }
            local_init[idx] = true;
            Ok(sp)
        }
        Instruction::LoadLocal(slot) => {
            let idx = usize::from(slot);
            if idx >= MAX_COMPILED_LOCALS || !local_init[idx] {
                return Err(EvalError::DomainError(
                    "LoadLocal references uninitialized or out-of-bounds slot".into(),
                ));
            }
            let next = sp + 1;
            if next > MAX_EVAL_DEPTH {
                return Err(EvalError::RecursionLimitExceeded(MAX_EVAL_DEPTH));
            }
            Ok(next)
        }
        Instruction::Unary(_) => {
            if sp < 1 {
                return Err(EvalError::DomainError("Stack underflow".into()));
            }
            Ok(sp)
        }
        Instruction::Binary(_) => {
            if sp < 2 {
                return Err(EvalError::DomainError("Stack underflow".into()));
            }
            Ok(sp - 1)
        }
        Instruction::Call(func) => {
            let arity = func.arity();
            if sp < arity {
                return Err(EvalError::DomainError("Stack underflow".into()));
            }
            Ok(sp + 1 - arity)
        }
    }
}

#[inline]
pub(super) fn exec_bytecode<T: EvalScalar, F: Fn(usize) -> T>(
    instructions: &[Instruction],
    load_var: F,
) -> T {
    let mut stack = [T::NAN; MAX_EVAL_DEPTH];
    let mut locals = [T::NAN; MAX_COMPILED_LOCALS];
    let mut sp = 0usize;
    for &inst in instructions {
        if !exec_instruction(inst, &mut stack, &mut locals, &mut sp, &load_var) {
            return T::NAN;
        }
    }
    if sp == 1 { stack[0] } else { T::NAN }
}

#[inline]
fn exec_instruction<T: EvalScalar, F: Fn(usize) -> T>(
    inst: Instruction,
    stack: &mut [T; MAX_EVAL_DEPTH],
    locals: &mut [T; MAX_COMPILED_LOCALS],
    sp: &mut usize,
    load_var: &F,
) -> bool {
    match inst {
        Instruction::PushConst(c) => push_val(stack, sp, T::from_real(c)),
        Instruction::PushImagUnit => push_val(stack, sp, T::imag_unit()),
        Instruction::LoadVar(slot) => push_val(stack, sp, load_var(usize::from(slot))),
        Instruction::TeeLocal(slot) => {
            let idx = usize::from(slot);
            if *sp < 1 || idx >= MAX_COMPILED_LOCALS {
                return false;
            }
            locals[idx] = stack[*sp - 1];
            true
        }
        Instruction::LoadLocal(slot) => {
            let idx = usize::from(slot);
            if idx >= MAX_COMPILED_LOCALS {
                return false;
            }
            push_val(stack, sp, locals[idx])
        }
        Instruction::Unary(op) => {
            if *sp < 1 {
                return false;
            }
            stack[*sp - 1] = eval_unary(op, stack[*sp - 1]);
            true
        }
        Instruction::Binary(op) => {
            if *sp < 2 {
                return false;
            }
            let r = stack[*sp - 1];
            let l = stack[*sp - 2];
            stack[*sp - 2] = eval_binop(op, l, r);
            *sp -= 1;
            true
        }
        Instruction::Call(func) => {
            let arity = func.arity();
            if *sp < arity {
                return false;
            }
            let base = *sp - arity;
            stack[base] = eval_func(func, &stack[base..*sp]);
            *sp = base + 1;
            true
        }
    }
}

#[inline]
fn push_val<T: Copy>(stack: &mut [T; MAX_EVAL_DEPTH], sp: &mut usize, val: T) -> bool {
    if *sp >= MAX_EVAL_DEPTH {
        return false;
    }
    stack[*sp] = val;
    *sp += 1;
    true
}
