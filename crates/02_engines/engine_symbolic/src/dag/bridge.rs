// [cite:engine_symbolic]
//! Lowering and lifting bridges between [`ArenaDag`], [`Expr`], and [`CompiledExpr`].

use super::arena_dag::{ArenaDag, dag_workspace_bytes};
use super::bridge_helpers::{
    lookup_universal_const, lower_dag_to_compiled_expr, map_func1, resolve_or_insert_var,
    unmap_func1,
};
use super::node::{DagFunc2, DagOp, MAX_DAG_DEPTH, NodeId};
use crate::error::SymbolicError;
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use math_commons::ast::{BinaryOp, CompiledExpr, Expr, Func, UnaryOp};
use math_memory::OwnedByteArena;

const DEFAULT_BRIDGE_CAPACITY: usize = 512;
const MAX_LOWERED_EXPR_NODES: usize = 4_096;

enum LiftFrame<'e> {
    Visit { expr: &'e Expr, depth: usize },
    ApplyUnary(UnaryOp),
    ApplyBinary(BinaryOp),
    ApplyFunc(Func, usize),
}

enum LowerFrame {
    Visit { id: NodeId, depth: usize },
    Build(NodeId),
}

/// Simplifies an [`Expr`] through a canonicalizing [`ArenaDag`] and lowers it back to [`Expr`].
pub fn simplify_expr(expr: &Expr) -> Result<Expr, SymbolicError> {
    let mut arena =
        OwnedByteArena::try_with_capacity(dag_workspace_bytes(DEFAULT_BRIDGE_CAPACITY))?;
    let mut dag = ArenaDag::new(&mut arena, DEFAULT_BRIDGE_CAPACITY)?;
    let mut var_names = Vec::new();
    let root = dag.intern_expr(expr, &[], &mut var_names, false)?;
    dag.to_expr(root, &var_names)
}

/// Differentiates `expr` `order` times with respect to `wrt_var` inside an [`ArenaDag`] and lowers the simplified result to [`Expr`].
pub fn differentiate_expr(expr: &Expr, wrt_var: &str, order: usize) -> Result<Expr, SymbolicError> {
    let cap = DEFAULT_BRIDGE_CAPACITY.saturating_mul(order.max(1));
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(cap))?;
    let mut dag = ArenaDag::new(&mut arena, cap)?;
    let mut var_names = vec![wrt_var.to_string()];
    let mut current = dag.intern_expr(expr, &[wrt_var], &mut var_names, false)?;
    for _ in 0..order {
        current = dag.differentiate(current, 0)?;
    }
    dag.to_expr(current, &var_names)
}

/// Simplifies `expr` through [`ArenaDag`] and lowers shared DAG nodes to CSE [`CompiledExpr`] bytecode.
pub fn compile_simplified(expr: &Expr) -> Result<CompiledExpr, SymbolicError> {
    let mut arena =
        OwnedByteArena::try_with_capacity(dag_workspace_bytes(DEFAULT_BRIDGE_CAPACITY))?;
    let mut dag = ArenaDag::new(&mut arena, DEFAULT_BRIDGE_CAPACITY)?;
    let mut var_names = Vec::new();
    let root = dag.intern_expr(expr, &[], &mut var_names, false)?;
    lower_dag_to_compiled_expr(&dag, root, var_names, 0)
}

/// Simplifies `expr` preserving explicit `axes` slots `0..axes.len()` and lowers to CSE [`CompiledExpr`].
pub fn compile_simplified_with_vars(
    expr: &Expr,
    axes: &[&str],
) -> Result<CompiledExpr, SymbolicError> {
    let mut arena =
        OwnedByteArena::try_with_capacity(dag_workspace_bytes(DEFAULT_BRIDGE_CAPACITY))?;
    let mut dag = ArenaDag::new(&mut arena, DEFAULT_BRIDGE_CAPACITY)?;
    let mut var_names: Vec<String> = axes.iter().map(|&s| s.to_string()).collect();
    let root = dag.intern_expr(expr, axes, &mut var_names, false)?;
    lower_dag_to_compiled_expr(&dag, root, var_names, axes.len())
}

/// Differentiates `expr` `order` times with respect to `wrt_var` and lowers to CSE [`CompiledExpr`] with `axes` + `shared_params`.
pub fn compile_derivative_with_vars(
    expr: &Expr,
    wrt_var: &str,
    order: usize,
    axes: &[&str],
    shared_params: &[&str],
) -> Result<CompiledExpr, SymbolicError> {
    let cap = DEFAULT_BRIDGE_CAPACITY.saturating_mul(order.max(1));
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(cap))?;
    let mut dag = ArenaDag::new(&mut arena, cap)?;
    let mut var_names: Vec<String> = axes.iter().map(|&s| s.to_string()).collect();
    for &p in shared_params {
        if !var_names.iter().any(|v| v == p) {
            var_names.push(p.to_string());
        }
    }
    let wrt_slot = resolve_or_insert_var(&mut var_names, wrt_var)?;
    let mut current = dag.intern_expr(expr, axes, &mut var_names, false)?;
    for _ in 0..order {
        current = dag.differentiate(current, wrt_slot)?;
    }
    lower_dag_to_compiled_expr(&dag, current, var_names, axes.len())
}

impl<'a> ArenaDag<'a> {
    /// Interns a [`math_commons::ast::Expr`] iteratively into this [`ArenaDag`].
    pub fn intern_expr(
        &mut self,
        root: &Expr,
        axes: &[&str],
        var_names: &mut Vec<String>,
        complex_mode: bool,
    ) -> Result<NodeId, SymbolicError> {
        for &ax in axes {
            let _ = resolve_or_insert_var(var_names, ax)?;
        }
        let mut work = vec![LiftFrame::Visit {
            expr: root,
            depth: 0,
        }];
        let mut vals: Vec<NodeId> = Vec::with_capacity(16);

        while let Some(frame) = work.pop() {
            match frame {
                LiftFrame::Visit { expr, depth } => {
                    if depth >= MAX_DAG_DEPTH {
                        return Err(SymbolicError::DepthLimitExceeded {
                            limit: MAX_DAG_DEPTH,
                        });
                    }
                    self.visit_lift_expr(
                        expr,
                        depth,
                        axes,
                        var_names,
                        complex_mode,
                        &mut work,
                        &mut vals,
                    )?;
                }
                LiftFrame::ApplyUnary(op) => {
                    let arg = vals
                        .pop()
                        .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                    let res = match op {
                        UnaryOp::Pos => arg,
                        UnaryOp::Neg => self.neg(arg)?,
                    };
                    vals.push(res);
                }
                LiftFrame::ApplyBinary(op) => {
                    let rhs = vals
                        .pop()
                        .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                    let lhs = vals
                        .pop()
                        .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                    let res = match op {
                        BinaryOp::Add => self.add(lhs, rhs)?,
                        BinaryOp::Sub => self.sub(lhs, rhs)?,
                        BinaryOp::Mul => self.mul(lhs, rhs)?,
                        BinaryOp::Div => self.div(lhs, rhs)?,
                        BinaryOp::Pow => self.pow(lhs, rhs)?,
                    };
                    vals.push(res);
                }
                LiftFrame::ApplyFunc(func, arity) => {
                    let res = self.apply_lifted_func(func, arity, &mut vals)?;
                    vals.push(res);
                }
            }
        }
        vals.pop()
            .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_lift_expr<'e>(
        &mut self,
        expr: &'e Expr,
        depth: usize,
        axes: &[&str],
        var_names: &mut Vec<String>,
        complex_mode: bool,
        work: &mut Vec<LiftFrame<'e>>,
        vals: &mut Vec<NodeId>,
    ) -> Result<(), SymbolicError> {
        match expr {
            Expr::Number(n) => vals.push(self.constant(*n)?),
            Expr::Variable(name) => {
                let id = self.intern_ident(name, axes, var_names, complex_mode)?;
                vals.push(id);
            }
            Expr::Unary { op, expr: sub } => {
                work.push(LiftFrame::ApplyUnary(*op));
                work.push(LiftFrame::Visit {
                    expr: sub,
                    depth: depth + 1,
                });
            }
            Expr::Binary { op, left, right } => {
                work.push(LiftFrame::ApplyBinary(*op));
                work.push(LiftFrame::Visit {
                    expr: right,
                    depth: depth + 1,
                });
                work.push(LiftFrame::Visit {
                    expr: left,
                    depth: depth + 1,
                });
            }
            Expr::Function { func, args } => {
                if args.len() != func.arity() {
                    return Err(SymbolicError::DimensionMismatch {
                        expected: func.arity(),
                        actual: args.len(),
                    });
                }
                work.push(LiftFrame::ApplyFunc(*func, args.len()));
                for arg in args.iter().rev() {
                    work.push(LiftFrame::Visit {
                        expr: arg,
                        depth: depth + 1,
                    });
                }
            }
        }
        Ok(())
    }

    fn intern_ident(
        &mut self,
        name: &str,
        axes: &[&str],
        var_names: &mut Vec<String>,
        complex_mode: bool,
    ) -> Result<NodeId, SymbolicError> {
        if axes.contains(&name) || var_names.iter().any(|v| v == name) {
            let slot = resolve_or_insert_var(var_names, name)?;
            return self.variable(slot);
        }
        if complex_mode && (name == "i" || name == "I") {
            return self.imag_unit();
        }
        if let Some(c) = lookup_universal_const(name) {
            return self.constant(c);
        }
        let slot = resolve_or_insert_var(var_names, name)?;
        self.variable(slot)
    }

    fn apply_lifted_func(
        &mut self,
        func: Func,
        arity: usize,
        vals: &mut Vec<NodeId>,
    ) -> Result<NodeId, SymbolicError> {
        match arity {
            1 => {
                let a = vals
                    .pop()
                    .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                self.func1(map_func1(func)?, a)
            }
            2 => {
                let b = vals
                    .pop()
                    .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                let a = vals
                    .pop()
                    .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                let f2 = match func {
                    Func::Min => DagFunc2::Min,
                    Func::Max => DagFunc2::Max,
                    Func::Atan2 => DagFunc2::Atan2,
                    _ => return Err(SymbolicError::UnsupportedOperation { op: "func2" }),
                };
                self.func2(f2, a, b)
            }
            3 => {
                let hi = vals
                    .pop()
                    .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                let lo = vals
                    .pop()
                    .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                let x = vals
                    .pop()
                    .ok_or(SymbolicError::InvalidIndex { index: 0, len: 0 })?;
                self.clamp(x, lo, hi)
            }
            _ => Err(SymbolicError::UnsupportedOperation { op: "func_arity" }),
        }
    }

    /// Lowers `root` iteratively back into a bounded [`Expr`] tree using `var_names`.
    pub fn to_expr(&self, root: NodeId, var_names: &[String]) -> Result<Expr, SymbolicError> {
        if root.index() >= self.len {
            return Err(SymbolicError::InvalidIndex {
                index: root.index(),
                len: self.len,
            });
        }
        let mut built: Vec<Option<Expr>> = vec![None; self.len];
        let mut sizes: Vec<usize> = vec![0; self.len];
        let mut stack = vec![LowerFrame::Visit { id: root, depth: 0 }];

        while let Some(frame) = stack.pop() {
            match frame {
                LowerFrame::Visit { id, depth } => {
                    if built[id.index()].is_some() {
                        continue;
                    }
                    if depth >= MAX_DAG_DEPTH {
                        return Err(SymbolicError::DepthLimitExceeded {
                            limit: MAX_DAG_DEPTH,
                        });
                    }
                    stack.push(LowerFrame::Build(id));
                    for child in self.node_children(id).into_iter().flatten() {
                        if built[child.index()].is_none() {
                            stack.push(LowerFrame::Visit {
                                id: child,
                                depth: depth + 1,
                            });
                        }
                    }
                }
                LowerFrame::Build(id) => {
                    if built[id.index()].is_none() {
                        let mut node_size = 1usize;
                        for child in self.node_children(id).into_iter().flatten() {
                            node_size = node_size.saturating_add(sizes[child.index()]);
                        }
                        if node_size > MAX_LOWERED_EXPR_NODES {
                            return Err(SymbolicError::CapacityExceeded {
                                required: node_size,
                                capacity: MAX_LOWERED_EXPR_NODES,
                            });
                        }
                        let expr = self.build_lowered_node(id, var_names, &built)?;
                        sizes[id.index()] = node_size;
                        built[id.index()] = Some(expr);
                    }
                }
            }
        }
        built[root.index()]
            .take()
            .ok_or(SymbolicError::InvalidIndex {
                index: root.index(),
                len: self.len,
            })
    }

    pub(super) fn node_children(&self, id: NodeId) -> [Option<NodeId>; 3] {
        match self.decode_unchecked(id.index()) {
            DagOp::Const(_) | DagOp::Var(_) | DagOp::ImagUnit => [None, None, None],
            DagOp::Neg(a) | DagOp::Func1(_, a) => [Some(a), None, None],
            DagOp::Clamp(x, lo, hi) => [Some(x), Some(lo), Some(hi)],
            DagOp::Add(a, b)
            | DagOp::Sub(a, b)
            | DagOp::Mul(a, b)
            | DagOp::Div(a, b)
            | DagOp::Pow(a, b)
            | DagOp::Func2(_, a, b) => [Some(a), Some(b), None],
        }
    }

    fn build_lowered_node(
        &self,
        id: NodeId,
        var_names: &[String],
        built: &[Option<Expr>],
    ) -> Result<Expr, SymbolicError> {
        let get = |cid: NodeId| -> Result<Expr, SymbolicError> {
            built[cid.index()]
                .clone()
                .ok_or(SymbolicError::InvalidIndex {
                    index: cid.index(),
                    len: self.len,
                })
        };
        match self.decode_unchecked(id.index()) {
            DagOp::Const(v) => Ok(Expr::Number(v)),
            DagOp::Var(slot) => {
                let name = var_names
                    .get(usize::from(slot))
                    .ok_or(SymbolicError::UnknownVariable { var_id: slot })?;
                Ok(Expr::Variable(name.clone()))
            }
            DagOp::ImagUnit => Ok(Expr::Variable("i".to_string())),
            DagOp::Neg(a) => Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(get(a)?),
            }),
            DagOp::Add(a, b) => {
                if let DagOp::Neg(pos_b) = self.decode_unchecked(b.index()) {
                    return Ok(Expr::Binary {
                        op: BinaryOp::Sub,
                        left: Box::new(get(a)?),
                        right: Box::new(get(pos_b)?),
                    });
                }
                Ok(Expr::binary(BinaryOp::Add, get(a)?, get(b)?))
            }
            DagOp::Sub(a, b) => Ok(Expr::binary(BinaryOp::Sub, get(a)?, get(b)?)),
            DagOp::Mul(a, b) => Ok(Expr::binary(BinaryOp::Mul, get(a)?, get(b)?)),
            DagOp::Div(a, b) => Ok(Expr::binary(BinaryOp::Div, get(a)?, get(b)?)),
            DagOp::Pow(a, b) => Ok(Expr::binary(BinaryOp::Pow, get(a)?, get(b)?)),
            other => Self::build_lowered_call(other, &get),
        }
    }

    fn build_lowered_call(
        op: DagOp,
        get: &dyn Fn(NodeId) -> Result<Expr, SymbolicError>,
    ) -> Result<Expr, SymbolicError> {
        match op {
            DagOp::Func1(f, a) => Ok(Expr::Function {
                func: unmap_func1(f),
                args: vec![get(a)?],
            }),
            DagOp::Func2(f, a, b) => Ok(Expr::Function {
                func: match f {
                    DagFunc2::Min => Func::Min,
                    DagFunc2::Max => Func::Max,
                    DagFunc2::Atan2 => Func::Atan2,
                },
                args: vec![get(a)?, get(b)?],
            }),
            DagOp::Clamp(x, lo, hi) => Ok(Expr::Function {
                func: Func::Clamp,
                args: vec![get(x)?, get(lo)?, get(hi)?],
            }),
            _ => Err(SymbolicError::UnsupportedOperation { op: "lower_call" }),
        }
    }
}
