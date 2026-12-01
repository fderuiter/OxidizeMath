// [cite:pure_logic_order]
//! Arena-indexed SKI combinator calculus ($S, K, I$) with bounded normal-order reduction.

use crate::error::{LogicOrderError, LogicResult};

/// Handle into a [`SkiArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SkiId(pub u32);

/// Combinator expression node in a [`SkiArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SkiNode {
    /// Substitution combinator $S x y z \to (x z)(y z)$.
    S,
    /// Constant combinator $K x y \to x$.
    K,
    /// Identity combinator $I x \to x$.
    I,
    /// Free combinator variable `v_id`.
    Var(u32),
    /// Binary application $(f\ a)$.
    App(SkiId, SkiId),
}

/// Caller-slice backed arena for SKI combinator graphs.
#[derive(Debug)]
pub struct SkiArena<'a> {
    nodes: &'a mut [SkiNode],
    len: usize,
}

impl<'a> SkiArena<'a> {
    /// Wraps a caller-owned slice as an empty [`SkiArena`].
    #[must_use]
    pub fn new(nodes: &'a mut [SkiNode]) -> Self {
        Self { nodes, len: 0 }
    }

    /// Number of allocated combinator nodes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no combinator nodes have been allocated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocates a [`SkiNode`] and returns its [`SkiId`].
    pub fn push(&mut self, node: SkiNode) -> LogicResult<SkiId> {
        if let SkiNode::App(f, a) = node {
            self.check(f)?;
            self.check(a)?;
        }
        if self.len >= self.nodes.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.nodes.len(),
            });
        }
        let id = SkiId(self.len as u32);
        self.nodes[self.len] = node;
        self.len += 1;
        Ok(id)
    }

    /// Allocates `S`.
    pub fn s(&mut self) -> LogicResult<SkiId> {
        self.push(SkiNode::S)
    }

    /// Allocates `K`.
    pub fn k(&mut self) -> LogicResult<SkiId> {
        self.push(SkiNode::K)
    }

    /// Allocates `I`.
    pub fn i(&mut self) -> LogicResult<SkiId> {
        self.push(SkiNode::I)
    }

    /// Allocates `Var(id)`.
    pub fn var(&mut self, id: u32) -> LogicResult<SkiId> {
        self.push(SkiNode::Var(id))
    }

    /// Allocates application `(func arg)`.
    pub fn app(&mut self, func: SkiId, arg: SkiId) -> LogicResult<SkiId> {
        self.push(SkiNode::App(func, arg))
    }

    /// Reads the [`SkiNode`] at `id`.
    pub fn node(&self, id: SkiId) -> LogicResult<SkiNode> {
        let idx = id.0 as usize;
        if idx >= self.len {
            return Err(LogicOrderError::InvalidNodeId {
                id: id.0,
                count: self.len,
            });
        }
        Ok(self.nodes[idx])
    }

    fn check(&self, id: SkiId) -> LogicResult<()> {
        if (id.0 as usize) < self.len {
            Ok(())
        } else {
            Err(LogicOrderError::InvalidNodeId {
                id: id.0,
                count: self.len,
            })
        }
    }
}

/// Explicit normal-order evaluation stack frame for [`reduce_ski`].
#[derive(Clone, Copy, Debug)]
pub enum SkiStepFrame {
    /// Inspect subterm for head redex or descend into application.
    Enter(SkiId),
    /// Resume after reducing left child of an application.
    BuildLeft {
        /// Original application node.
        orig: SkiId,
        /// Right argument node.
        right: SkiId,
    },
    /// Resume after reducing right child of an application.
    BuildRight {
        /// Original application node.
        orig: SkiId,
        /// Reduced left child.
        new_left: SkiId,
        /// Original left child.
        orig_left: SkiId,
    },
}

fn try_head_step(
    arena: &mut SkiArena<'_>,
    root: SkiId,
    spine: &mut [SkiId],
) -> LogicResult<Option<SkiId>> {
    let mut cur = root;
    let mut depth = 0usize;
    while let SkiNode::App(f, _) = arena.node(cur)? {
        if depth >= spine.len() {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: depth + 1,
                available: spine.len(),
            });
        }
        spine[depth] = cur;
        depth += 1;
        cur = f;
    }
    match arena.node(cur)? {
        SkiNode::I if depth >= 1 => {
            let SkiNode::App(_, x) = arena.node(spine[depth - 1])? else {
                return Ok(None);
            };
            rebuild_spine_tail(arena, x, &spine[..depth - 1]).map(Some)
        }
        SkiNode::K if depth >= 2 => {
            let SkiNode::App(_, x) = arena.node(spine[depth - 1])? else {
                return Ok(None);
            };
            rebuild_spine_tail(arena, x, &spine[..depth - 2]).map(Some)
        }
        SkiNode::S if depth >= 3 => {
            let SkiNode::App(_, x) = arena.node(spine[depth - 1])? else {
                return Ok(None);
            };
            let SkiNode::App(_, y) = arena.node(spine[depth - 2])? else {
                return Ok(None);
            };
            let SkiNode::App(_, z) = arena.node(spine[depth - 3])? else {
                return Ok(None);
            };
            let xz = arena.app(x, z)?;
            let yz = arena.app(y, z)?;
            let head = arena.app(xz, yz)?;
            rebuild_spine_tail(arena, head, &spine[..depth - 3]).map(Some)
        }
        _ => Ok(None),
    }
}

fn rebuild_spine_tail(
    arena: &mut SkiArena<'_>,
    mut acc: SkiId,
    outer_apps: &[SkiId],
) -> LogicResult<SkiId> {
    for &app_id in outer_apps.iter().rev() {
        let SkiNode::App(_, arg) = arena.node(app_id)? else {
            return Err(LogicOrderError::InvalidNodeId {
                id: app_id.0,
                count: arena.len(),
            });
        };
        acc = arena.app(acc, arg)?;
    }
    Ok(acc)
}

fn push_two_frames(
    frames: &mut [SkiStepFrame],
    ftop: &mut usize,
    first: SkiStepFrame,
    second: SkiStepFrame,
) -> LogicResult<()> {
    if *ftop + 2 > frames.len() {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: *ftop + 2,
            available: frames.len(),
        });
    }
    frames[*ftop] = first;
    frames[*ftop + 1] = second;
    *ftop += 2;
    Ok(())
}

fn handle_ski_frame(
    frame: SkiStepFrame,
    arena: &mut SkiArena<'_>,
    spine: &mut [SkiId],
    frames: &mut [SkiStepFrame],
    ftop: &mut usize,
    ret: &mut Option<(SkiId, bool)>,
) -> LogicResult<()> {
    match frame {
        SkiStepFrame::Enter(node_id) => {
            if let Some(stepped) = try_head_step(arena, node_id, spine)? {
                *ret = Some((stepped, true));
            } else if let SkiNode::App(l, r) = arena.node(node_id)? {
                push_two_frames(
                    frames,
                    ftop,
                    SkiStepFrame::BuildLeft {
                        orig: node_id,
                        right: r,
                    },
                    SkiStepFrame::Enter(l),
                )?;
            } else {
                *ret = Some((node_id, false));
            }
        }
        SkiStepFrame::BuildLeft { orig, right } => {
            let (new_l, changed_l) = ret.unwrap_or((orig, false));
            let SkiNode::App(orig_l, _) = arena.node(orig)? else {
                *ret = Some((orig, false));
                return Ok(());
            };
            if changed_l {
                *ret = Some((arena.app(new_l, right)?, true));
            } else {
                push_two_frames(
                    frames,
                    ftop,
                    SkiStepFrame::BuildRight {
                        orig,
                        new_left: new_l,
                        orig_left: orig_l,
                    },
                    SkiStepFrame::Enter(right),
                )?;
            }
        }
        SkiStepFrame::BuildRight {
            orig,
            new_left,
            orig_left,
        } => {
            let (new_r, changed_r) = ret.unwrap_or((orig, false));
            *ret = Some(if changed_r || new_left != orig_left {
                (arena.app(new_left, new_r)?, true)
            } else {
                (orig, false)
            });
        }
    }
    Ok(())
}

fn reduce_one_normal_order(
    arena: &mut SkiArena<'_>,
    root: SkiId,
    spine: &mut [SkiId],
    frames: &mut [SkiStepFrame],
) -> LogicResult<Option<SkiId>> {
    if frames.is_empty() {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: 1,
            available: 0,
        });
    }
    frames[0] = SkiStepFrame::Enter(root);
    let mut ftop = 1usize;
    let mut ret: Option<(SkiId, bool)> = None;
    while ftop > 0 {
        ftop -= 1;
        let frame = frames[ftop];
        handle_ski_frame(frame, arena, spine, frames, &mut ftop, &mut ret)?;
    }
    Ok(ret.and_then(|(id, changed)| changed.then_some(id)))
}

/// Evaluates normal-order SKI combinator reduction to normal form within `max_steps` steps.
///
/// Uses caller-owned `spine_scratch` and `frame_scratch` (`len >= max_tree_depth * 2`) with zero
/// recursion and zero heap allocation, returning `(normal_form_id, steps_taken)`.
pub fn reduce_ski(
    arena: &mut SkiArena<'_>,
    mut root: SkiId,
    max_steps: usize,
    spine_scratch: &mut [SkiId],
    frame_scratch: &mut [SkiStepFrame],
) -> LogicResult<(SkiId, usize)> {
    arena.check(root)?;
    let mut steps = 0usize;
    while let Some(next_root) = reduce_one_normal_order(arena, root, spine_scratch, frame_scratch)?
    {
        steps += 1;
        if steps > max_steps {
            return Err(LogicOrderError::StepLimitExceeded { max_steps });
        }
        root = next_root;
    }
    Ok((root, steps))
}
