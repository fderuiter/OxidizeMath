// [cite:pure_logic_order]
//! Arena-indexed first-order logic ASTs and iterative Martelli-Montanari syntactic unification.

use crate::error::{LogicOrderError, LogicResult};

/// Zero-based handle into a [`TermArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TermId(pub u32);

/// First-order term node stored in a [`TermArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TermNode {
    /// First-order logic variable `x_var`.
    Var(u32),
    /// Ground constant symbol `c_id`.
    Const(u32),
    /// Function application $f_{\text{sym}}(t_1, \dots, t_k)$ referencing `args[args_start..args_start + arity]`.
    Func {
        /// Function symbol identifier.
        sym: u32,
        /// Start index in the arena's argument slice.
        args_start: u32,
        /// Number of child term arguments.
        arity: u16,
    },
}

/// Zero-based handle into a [`FolFormulaArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FolId(pub u32);

/// First-order formula AST node referencing terms in a [`TermArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FolNode {
    /// Truth constant.
    Const(bool),
    /// Predicate atom $P_{\text{pred}}(t_1, \dots, t_k)$ referencing `args[args_start..args_start + arity]`.
    Atom {
        /// Predicate symbol identifier.
        pred: u32,
        /// Start index in the term-argument slice.
        args_start: u32,
        /// Predicate arity.
        arity: u16,
    },
    /// Equality atom $t_1 = t_2$.
    Eq(TermId, TermId),
    /// Negation $\neg \varphi$.
    Not(FolId),
    /// Conjunction $\varphi \land \psi$.
    And(FolId, FolId),
    /// Disjunction $\varphi \lor \psi$.
    Or(FolId, FolId),
    /// Implication $\varphi \to \psi$.
    Implies(FolId, FolId),
    /// Universal quantification $\forall x_v.\, \varphi$.
    Forall {
        /// Quantified variable id.
        var: u32,
        /// Body formula id.
        body: FolId,
    },
    /// Existential quantification $\exists x_v.\, \varphi$.
    Exists {
        /// Quantified variable id.
        var: u32,
        /// Body formula id.
        body: FolId,
    },
}

/// Caller-slice backed first-order term arena.
#[derive(Debug)]
pub struct TermArena<'a> {
    nodes: &'a mut [TermNode],
    args: &'a mut [TermId],
    node_len: usize,
    arg_len: usize,
}

impl<'a> TermArena<'a> {
    /// Creates an empty [`TermArena`] backed by caller-owned node and argument slices.
    #[must_use]
    pub fn new(nodes: &'a mut [TermNode], args: &'a mut [TermId]) -> Self {
        Self {
            nodes,
            args,
            node_len: 0,
            arg_len: 0,
        }
    }

    /// Number of terms currently stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.node_len
    }

    /// Returns `true` when zero terms have been allocated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.node_len == 0
    }

    /// Inserts a variable term `x_var`.
    pub fn var(&mut self, var: u32) -> LogicResult<TermId> {
        self.push_node(TermNode::Var(var))
    }

    /// Inserts a constant term `c_id`.
    pub fn constant(&mut self, id: u32) -> LogicResult<TermId> {
        self.push_node(TermNode::Const(id))
    }

    /// Inserts a compound function term $f_{\text{sym}}(\text{children})$.
    pub fn func(&mut self, sym: u32, children: &[TermId]) -> LogicResult<TermId> {
        for &child in children {
            if (child.0 as usize) >= self.node_len {
                return Err(LogicOrderError::InvalidNodeId {
                    id: child.0,
                    count: self.node_len,
                });
            }
        }
        if children.len() > (u16::MAX as usize) || self.arg_len + children.len() > self.args.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.args.len(),
            });
        }
        let start = self.arg_len as u32;
        self.args[self.arg_len..self.arg_len + children.len()].copy_from_slice(children);
        self.arg_len += children.len();
        self.push_node(TermNode::Func {
            sym,
            args_start: start,
            arity: children.len() as u16,
        })
    }

    fn push_node(&mut self, node: TermNode) -> LogicResult<TermId> {
        if self.node_len >= self.nodes.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.nodes.len(),
            });
        }
        let id = TermId(self.node_len as u32);
        self.nodes[self.node_len] = node;
        self.node_len += 1;
        Ok(id)
    }

    /// Looks up a [`TermNode`] by [`TermId`].
    pub fn node(&self, id: TermId) -> LogicResult<TermNode> {
        let idx = id.0 as usize;
        if idx >= self.node_len {
            return Err(LogicOrderError::InvalidNodeId {
                id: id.0,
                count: self.node_len,
            });
        }
        Ok(self.nodes[idx])
    }

    /// Returns the child [`TermId`] slice of a compound term.
    pub fn children(&self, args_start: u32, arity: u16) -> LogicResult<&[TermId]> {
        let s = args_start as usize;
        let e = s + (arity as usize);
        if e > self.arg_len {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.arg_len,
            });
        }
        Ok(&self.args[s..e])
    }
}

/// Caller-slice backed first-order formula arena.
#[derive(Debug)]
pub struct FolFormulaArena<'a> {
    nodes: &'a mut [FolNode],
    len: usize,
}

impl<'a> FolFormulaArena<'a> {
    /// Creates an empty [`FolFormulaArena`] over a caller-provided slice.
    #[must_use]
    pub fn new(nodes: &'a mut [FolNode]) -> Self {
        Self { nodes, len: 0 }
    }

    /// Number of formulas stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero formulas are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends a validated [`FolNode`] to the arena.
    pub fn push(&mut self, node: FolNode) -> LogicResult<FolId> {
        match node {
            FolNode::Const(_) | FolNode::Atom { .. } | FolNode::Eq(_, _) => {}
            FolNode::Not(a) | FolNode::Forall { body: a, .. } | FolNode::Exists { body: a, .. } => {
                self.check(a)?
            }
            FolNode::And(a, b) | FolNode::Or(a, b) | FolNode::Implies(a, b) => {
                self.check(a)?;
                self.check(b)?;
            }
        }
        if self.len >= self.nodes.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.nodes.len(),
            });
        }
        let id = FolId(self.len as u32);
        self.nodes[self.len] = node;
        self.len += 1;
        Ok(id)
    }

    fn check(&self, id: FolId) -> LogicResult<()> {
        if (id.0 as usize) < self.len {
            Ok(())
        } else {
            Err(LogicOrderError::InvalidNodeId {
                id: id.0,
                count: self.len,
            })
        }
    }

    /// Populated formula slice.
    #[must_use]
    pub fn nodes(&self) -> &[FolNode] {
        &self.nodes[..self.len]
    }
}

/// Configuration for [`unify_terms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnifyConfig {
    /// Maximum substituted term depth permitted (`>= 1`).
    pub max_depth: usize,
    /// Maximum equation-reduction steps permitted.
    pub max_steps: usize,
}

impl Default for UnifyConfig {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_steps: 4096,
        }
    }
}

fn resolve_var_chain(
    arena: &TermArena<'_>,
    subst: &[Option<TermId>],
    mut term: TermId,
    max_steps: usize,
) -> LogicResult<TermId> {
    let mut hops = 0usize;
    while let TermNode::Var(v) = arena.node(term)? {
        let vi = v as usize;
        if vi >= subst.len() {
            return Err(LogicOrderError::InvalidVariable {
                var: v,
                max_vars: subst.len(),
            });
        }
        let Some(bound) = subst[vi] else {
            break;
        };
        hops += 1;
        if hops > max_steps {
            return Err(LogicOrderError::OccursCheckFailed {
                var: v,
                term: bound.0,
            });
        }
        term = bound;
    }
    Ok(term)
}

fn occurs_or_exceeds_depth(
    arena: &TermArena<'_>,
    subst: &[Option<TermId>],
    target_var: u32,
    root: TermId,
    max_depth: usize,
    stack: &mut [(TermId, usize)],
) -> LogicResult<()> {
    if stack.is_empty() {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: 1,
            available: 0,
        });
    }
    stack[0] = (root, 0);
    let mut top = 1usize;
    while top > 0 {
        top -= 1;
        let (raw_t, depth) = stack[top];
        if depth > max_depth {
            return Err(LogicOrderError::DepthLimitExceeded { max_depth });
        }
        let t = resolve_var_chain(arena, subst, raw_t, subst.len() + 1)?;
        match arena.node(t)? {
            TermNode::Var(v) if v == target_var => {
                return Err(LogicOrderError::OccursCheckFailed {
                    var: target_var,
                    term: root.0,
                });
            }
            TermNode::Var(_) | TermNode::Const(_) => {}
            TermNode::Func {
                args_start, arity, ..
            } => {
                let kids = arena.children(args_start, arity)?;
                if depth + 1 > max_depth && !kids.is_empty() {
                    return Err(LogicOrderError::DepthLimitExceeded { max_depth });
                }
                if top + kids.len() > stack.len() {
                    return Err(LogicOrderError::ScratchCapacityExceeded {
                        required: top + kids.len(),
                        available: stack.len(),
                    });
                }
                for &child in kids {
                    stack[top] = (child, depth + 1);
                    top += 1;
                }
            }
        }
    }
    Ok(())
}

fn check_term_depth_only(
    arena: &TermArena<'_>,
    subst: &[Option<TermId>],
    root: TermId,
    max_depth: usize,
    stack: &mut [(TermId, usize)],
) -> LogicResult<()> {
    occurs_or_exceeds_depth(arena, subst, u32::MAX, root, max_depth, stack)
}

fn unify_pair_step(
    arena: &TermArena<'_>,
    (l, r): (TermId, TermId),
    max_depth: usize,
    subst: &mut [Option<TermId>],
    eq_stack: &mut [(TermId, TermId)],
    eq_top: &mut usize,
    walk_stack: &mut [(TermId, usize)],
) -> LogicResult<()> {
    match (arena.node(l)?, arena.node(r)?) {
        (TermNode::Var(v), TermNode::Var(u)) if v == u => Ok(()),
        (TermNode::Var(v), _) => {
            occurs_or_exceeds_depth(arena, subst, v, r, max_depth, walk_stack)?;
            subst[v as usize] = Some(r);
            Ok(())
        }
        (_, TermNode::Var(v)) => {
            occurs_or_exceeds_depth(arena, subst, v, l, max_depth, walk_stack)?;
            subst[v as usize] = Some(l);
            Ok(())
        }
        (TermNode::Const(c1), TermNode::Const(c2)) => {
            if c1 == c2 {
                Ok(())
            } else {
                Err(LogicOrderError::ConstantClash { lhs: c1, rhs: c2 })
            }
        }
        (TermNode::Const(_), TermNode::Func { .. })
        | (TermNode::Func { .. }, TermNode::Const(_)) => Err(LogicOrderError::ConstantFuncClash),
        (
            TermNode::Func {
                sym: s1,
                args_start: a1,
                arity: k1,
            },
            TermNode::Func {
                sym: s2,
                args_start: a2,
                arity: k2,
            },
        ) => {
            if s1 != s2 || k1 != k2 {
                return Err(LogicOrderError::SymbolClash {
                    lhs_sym: s1,
                    lhs_arity: k1,
                    rhs_sym: s2,
                    rhs_arity: k2,
                });
            }
            let kids_l = arena.children(a1, k1)?;
            let kids_r = arena.children(a2, k2)?;
            if *eq_top + kids_l.len() > eq_stack.len() {
                return Err(LogicOrderError::ScratchCapacityExceeded {
                    required: *eq_top + kids_l.len(),
                    available: eq_stack.len(),
                });
            }
            for (&kl, &kr) in kids_l.iter().zip(kids_r.iter()).rev() {
                eq_stack[*eq_top] = (kl, kr);
                *eq_top += 1;
            }
            Ok(())
        }
    }
}

/// Computes the Most General Unifier (MGU) of `(lhs, rhs)` via iterative Martelli-Montanari
/// syntactic unification in caller-owned slices:
///
/// $$
/// \sigma = \mathrm{mgu}(s, t) \implies s\sigma = t\sigma, \qquad \forall \theta\,(s\theta = t\theta \implies \exists \tau,\ \theta = \sigma \circ \tau)
/// $$
///
/// Reference: Martelli & Montanari (1982), DOI: `10.1145/357162.357169`.
///
/// # Stability
///
/// Performs explicit iterative occurs-checks (`x \notin \mathrm{Vars}(t)`) and enforces
/// `config.max_depth` and `config.max_steps`, preventing cyclic infinite terms and stack overflow.
///
/// # Domain of Validity
///
/// Requires `subst` initialized (e.g. to `None`s for a fresh unification problem) with length
/// exceeding all variable indices in `lhs` and `rhs`, plus non-empty `eq_stack` and `walk_stack`.
pub fn unify_terms(
    arena: &TermArena<'_>,
    lhs: TermId,
    rhs: TermId,
    config: UnifyConfig,
    subst: &mut [Option<TermId>],
    eq_stack: &mut [(TermId, TermId)],
    walk_stack: &mut [(TermId, usize)],
) -> LogicResult<()> {
    if eq_stack.is_empty() {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: 1,
            available: 0,
        });
    }
    check_term_depth_only(arena, subst, lhs, config.max_depth, walk_stack)?;
    check_term_depth_only(arena, subst, rhs, config.max_depth, walk_stack)?;
    eq_stack[0] = (lhs, rhs);
    let mut eq_top = 1usize;
    let mut steps = 0usize;
    while eq_top > 0 {
        steps += 1;
        if steps > config.max_steps {
            return Err(LogicOrderError::StepLimitExceeded {
                max_steps: config.max_steps,
            });
        }
        eq_top -= 1;
        let (raw_l, raw_r) = eq_stack[eq_top];
        let l = resolve_var_chain(arena, subst, raw_l, subst.len() + 1)?;
        let r = resolve_var_chain(arena, subst, raw_r, subst.len() + 1)?;
        if l != r {
            unify_pair_step(
                arena,
                (l, r),
                config.max_depth,
                subst,
                eq_stack,
                &mut eq_top,
                walk_stack,
            )?;
        }
    }
    Ok(())
}
