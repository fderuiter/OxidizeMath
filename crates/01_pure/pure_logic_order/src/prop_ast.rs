// [cite:pure_logic_order]
//! Arena-indexed propositional logic ASTs, non-recursive truth evaluation, and finite quantifiers.

use crate::error::{LogicOrderError, LogicResult};

/// Zero-based handle into a [`PropArena`] slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PropId(pub u32);

/// Propositional formula node stored in a caller-owned [`PropArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PropNode {
    /// Boolean constant (`true` or `false`).
    Const(bool),
    /// Propositional variable `x_var` (`0`-indexed).
    Var(u32),
    /// Logical negation $\neg \varphi$.
    Not(PropId),
    /// Logical conjunction $\varphi \land \psi$.
    And(PropId, PropId),
    /// Logical disjunction $\varphi \lor \psi$.
    Or(PropId, PropId),
    /// Material implication $\varphi \to \psi$.
    Implies(PropId, PropId),
    /// Biconditional equivalence $\varphi \leftrightarrow \psi$.
    Iff(PropId, PropId),
    /// Exclusive disjunction $\varphi \oplus \psi$.
    Xor(PropId, PropId),
}

/// Caller-slice backed DAG arena for propositional formulas.
///
/// Children always precede parents (`child.0 < parent.0`), guaranteeing acyclic topological order
/// and linear-time non-recursive bottom-up evaluation.
#[derive(Debug)]
pub struct PropArena<'a> {
    buf: &'a mut [PropNode],
    len: usize,
}

impl<'a> PropArena<'a> {
    /// Wraps a caller-owned slice as an initially empty propositional formula arena.
    #[must_use]
    pub fn new(buf: &'a mut [PropNode]) -> Self {
        Self { buf, len: 0 }
    }

    /// Number of nodes currently stored in the arena.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the arena contains zero nodes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Immutable view over the populated slice of nodes.
    #[must_use]
    pub fn nodes(&self) -> &[PropNode] {
        &self.buf[..self.len]
    }

    fn check_id(&self, id: PropId) -> LogicResult<()> {
        if (id.0 as usize) < self.len {
            Ok(())
        } else {
            Err(LogicOrderError::InvalidNodeId {
                id: id.0,
                count: self.len,
            })
        }
    }

    /// Appends a validated [`PropNode`] to the arena and returns its [`PropId`].
    pub fn push(&mut self, node: PropNode) -> LogicResult<PropId> {
        match node {
            PropNode::Const(_) | PropNode::Var(_) => {}
            PropNode::Not(a) => self.check_id(a)?,
            PropNode::And(a, b)
            | PropNode::Or(a, b)
            | PropNode::Implies(a, b)
            | PropNode::Iff(a, b)
            | PropNode::Xor(a, b) => {
                self.check_id(a)?;
                self.check_id(b)?;
            }
        }
        if self.len >= self.buf.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.buf.len(),
            });
        }
        let id = PropId(self.len as u32);
        self.buf[self.len] = node;
        self.len += 1;
        debug_assert!(self.len <= self.buf.len());
        Ok(id)
    }

    /// Inserts a Boolean constant node.
    pub fn const_bool(&mut self, value: bool) -> LogicResult<PropId> {
        self.push(PropNode::Const(value))
    }

    /// Inserts a `0`-indexed propositional variable `Var(var)`.
    pub fn var(&mut self, var: u32) -> LogicResult<PropId> {
        self.push(PropNode::Var(var))
    }

    /// Inserts $\neg a$.
    pub fn not(&mut self, a: PropId) -> LogicResult<PropId> {
        self.push(PropNode::Not(a))
    }

    /// Inserts $a \land b$.
    pub fn and(&mut self, a: PropId, b: PropId) -> LogicResult<PropId> {
        self.push(PropNode::And(a, b))
    }

    /// Inserts $a \lor b$.
    pub fn or(&mut self, a: PropId, b: PropId) -> LogicResult<PropId> {
        self.push(PropNode::Or(a, b))
    }

    /// Inserts $a \to b$.
    pub fn implies(&mut self, a: PropId, b: PropId) -> LogicResult<PropId> {
        self.push(PropNode::Implies(a, b))
    }

    /// Inserts $a \leftrightarrow b$.
    pub fn iff(&mut self, a: PropId, b: PropId) -> LogicResult<PropId> {
        self.push(PropNode::Iff(a, b))
    }

    /// Inserts $a \oplus b$.
    pub fn xor(&mut self, a: PropId, b: PropId) -> LogicResult<PropId> {
        self.push(PropNode::Xor(a, b))
    }
}

fn check_prior(child: PropId, idx: usize, count: usize) -> LogicResult<usize> {
    let c = child.0 as usize;
    if c < idx {
        Ok(c)
    } else {
        Err(LogicOrderError::InvalidNodeId { id: child.0, count })
    }
}

/// Evaluates `root` in a topological `nodes` slice under variable truth `assignment` using `scratch`.
///
/// `scratch` must have length at least `(root.0 as usize) + 1`. Executes iteratively in $O(|V|)$
/// steps with zero recursion and zero heap allocation.
pub fn eval_prop(
    nodes: &[PropNode],
    root: PropId,
    assignment: &[bool],
    scratch: &mut [bool],
) -> LogicResult<bool> {
    let r = root.0 as usize;
    if r >= nodes.len() {
        return Err(LogicOrderError::InvalidNodeId {
            id: root.0,
            count: nodes.len(),
        });
    }
    if scratch.len() <= r {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: r + 1,
            available: scratch.len(),
        });
    }
    for i in 0..=r {
        scratch[i] = match nodes[i] {
            PropNode::Const(v) => v,
            PropNode::Var(v) => {
                let vi = v as usize;
                if vi >= assignment.len() {
                    return Err(LogicOrderError::InvalidVariable {
                        var: v,
                        max_vars: assignment.len(),
                    });
                }
                assignment[vi]
            }
            PropNode::Not(a) => !scratch[check_prior(a, i, nodes.len())?],
            PropNode::And(a, b) => {
                scratch[check_prior(a, i, nodes.len())?] && scratch[check_prior(b, i, nodes.len())?]
            }
            PropNode::Or(a, b) => {
                scratch[check_prior(a, i, nodes.len())?] || scratch[check_prior(b, i, nodes.len())?]
            }
            PropNode::Implies(a, b) => {
                !scratch[check_prior(a, i, nodes.len())?]
                    || scratch[check_prior(b, i, nodes.len())?]
            }
            PropNode::Iff(a, b) => {
                scratch[check_prior(a, i, nodes.len())?] == scratch[check_prior(b, i, nodes.len())?]
            }
            PropNode::Xor(a, b) => {
                scratch[check_prior(a, i, nodes.len())?] ^ scratch[check_prior(b, i, nodes.len())?]
            }
        };
    }
    Ok(scratch[r])
}

/// Evaluates bounded universal quantification $\forall x \in \text{domain},\; P(x)$.
#[must_use]
pub fn forall_slice<T, F: FnMut(&T) -> bool>(domain: &[T], mut predicate: F) -> bool {
    domain.iter().all(&mut predicate)
}

/// Evaluates bounded existential quantification $\exists x \in \text{domain},\; P(x)$.
#[must_use]
pub fn exists_slice<T, F: FnMut(&T) -> bool>(domain: &[T], mut predicate: F) -> bool {
    domain.iter().any(&mut predicate)
}

/// Evaluates $\neg(\forall x \in \text{domain},\; P(x)) \equiv \exists x \in \text{domain},\; \neg P(x)$.
#[must_use]
pub fn negate_forall_slice<T, F: FnMut(&T) -> bool>(domain: &[T], mut predicate: F) -> bool {
    let res = domain.iter().any(|x| !predicate(x));
    debug_assert_eq!(res, !domain.is_empty() && res);
    res
}

/// Evaluates $\neg(\exists x \in \text{domain},\; P(x)) \equiv \forall x \in \text{domain},\; \neg P(x)$.
#[must_use]
pub fn negate_exists_slice<T, F: FnMut(&T) -> bool>(domain: &[T], mut predicate: F) -> bool {
    domain.iter().all(|x| !predicate(x))
}

/// Verifies a bounded natural-number induction invariant $P(\text{base}) \land \forall k < \text{steps},\; (P(b+k) \to P(b+k+1))$.
#[must_use]
pub fn verify_bounded_induction<F: FnMut(u64) -> bool>(
    base: u64,
    steps: u64,
    mut property: F,
) -> bool {
    let mut prev = property(base);
    if !prev {
        return false;
    }
    let mut k = 0u64;
    while k < steps {
        let Some(next_n) = base.checked_add(k + 1) else {
            return false;
        };
        let curr = property(next_n);
        if prev && !curr {
            return false;
        }
        prev = curr;
        k += 1;
    }
    true
}
