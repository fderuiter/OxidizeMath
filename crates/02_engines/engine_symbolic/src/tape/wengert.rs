// [cite:engine_symbolic]
//! Core flat Wengert list [`ReverseTape`] carved from [`SolverWorkspace`].

use crate::error::SymbolicError;
use math_memory::{ByteCursor, SolverWorkspace, padded_slice_bytes};
use math_scalars::RealField;

pub(crate) const OP_SCALAR_UNARY: u8 = 1;
pub(crate) const OP_SCALAR_BINARY: u8 = 2;
pub(crate) const OP_ADD_SLICES: u8 = 3;
pub(crate) const OP_RELU_SLICE: u8 = 4;
pub(crate) const OP_LEAKY_RELU_SLICE: u8 = 5;
pub(crate) const OP_LINEAR_COL: u8 = 6;
pub(crate) const OP_LINEAR_ROW: u8 = 7;
pub(crate) const OP_MATMUL_COL: u8 = 8;
pub(crate) const OP_MATMUL_ROW: u8 = 9;
pub(crate) const OP_ADD_ROW_BIAS_COL: u8 = 10;
pub(crate) const OP_LAYER_NORM: u8 = 11;
pub(crate) const OP_SOFTMAX: u8 = 12;
pub(crate) const OP_VOLUME_RAY_MARCH: u8 = 13;
pub(crate) const OP_GAUSSIAN_SPLAT: u8 = 14;

/// Handle indexing a single primal/adjoint scalar slot inside a [`ReverseTape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TapeVar(pub u32);

impl TapeVar {
    /// Sentinel value indicating an omitted optional operand (e.g. omitted bias).
    pub const NONE: Self = Self(u32::MAX);

    /// Zero-based index inside the parent [`ReverseTape`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Contiguous slice `[start .. start + len)` of [`TapeVar`] slots inside a [`ReverseTape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TapeSlice {
    /// Starting variable index.
    pub start: u32,
    /// Number of contiguous scalar slots.
    pub len: u32,
}

impl TapeSlice {
    /// Returns the `offset`-th [`TapeVar`] inside this slice.
    #[inline]
    #[must_use]
    pub const fn var(self, offset: usize) -> TapeVar {
        TapeVar(self.start + offset as u32)
    }

    /// Number of scalar variables in this contiguous slice.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Returns `true` if `len == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Capacity configuration for carving a [`ReverseTape`] from a [`SolverWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TapeCapacity {
    /// Maximum scalar variable slots (`values` and `adjoints`).
    pub vars: usize,
    /// Maximum recorded Wengert tape operations.
    pub ops: usize,
    /// Auxiliary scalar metadata pool (`meta_t`) for cached local partials and normalizers.
    pub meta_scalars: usize,
    /// Auxiliary integer metadata pool (`meta_u32`) for block tensor dimensions and offsets.
    pub meta_indices: usize,
}

impl TapeCapacity {
    /// Balanced capacity preset given `vars` and `ops` counts.
    #[inline]
    #[must_use]
    pub const fn new(vars: usize, ops: usize) -> Self {
        let v = if vars < 16 { 16 } else { vars };
        let o = if ops < 16 { 16 } else { ops };
        Self {
            vars: v,
            ops: o,
            meta_scalars: o * 2 + v,
            meta_indices: o * 6 + 32,
        }
    }
}

/// Computes a conservative byte budget for carving a [`ReverseTape<T>`] with `cap`.
#[inline]
#[must_use]
pub const fn tape_workspace_bytes<T: RealField>(cap: TapeCapacity) -> usize {
    let Some(b_val) = padded_slice_bytes::<T>(cap.vars) else {
        return usize::MAX;
    };
    let Some(b_adj) = padded_slice_bytes::<T>(cap.vars) else {
        return usize::MAX;
    };
    let Some(b_mt) = padded_slice_bytes::<T>(cap.meta_scalars) else {
        return usize::MAX;
    };
    let Some(b_op) = padded_slice_bytes::<u8>(cap.ops) else {
        return usize::MAX;
    };
    let Some(b_u32) = padded_slice_bytes::<u32>(cap.ops * 4 + cap.meta_indices) else {
        return usize::MAX;
    };
    b_val
        .saturating_add(b_adj)
        .saturating_add(b_mt)
        .saturating_add(b_op)
        .saturating_add(b_u32)
        .saturating_add(256)
}

/// Flat Wengert reverse-mode automatic differentiation tape generic over `T: RealField`.
///
/// Mathematical form (adjoint sensitivity propagation):
/// $$\bar{v}_i = \frac{\partial \mathcal{L}}{\partial v_i} = \sum_{j : i \in \operatorname{pa}(j)} \bar{v}_j \frac{\partial \phi_j}{\partial v_i}$$
///
/// Reference: A. G. Baydin, B. A. Pearlmutter, A. A. Radul, J. M. Siskind,
/// *"Automatic Differentiation in Machine Learning: a Survey"*, JMLR 18(153):1–43 (2018);
/// `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Linear reverse sweep accumulates adjoint sensitivities in exact reverse topological order
/// with zero recursion and numerically stabilized `LayerNorm` / log-sum-exp `Softmax` pullbacks.
///
/// # Domain of Validity
/// Valid for finite real primal evaluations (`f32`, `f64`) within the pre-allocated `TapeCapacity`.
#[derive(Debug)]
pub struct ReverseTape<'a, T: RealField> {
    pub(crate) values: &'a mut [T],
    pub(crate) adjoints: &'a mut [T],
    pub(crate) meta_t: &'a mut [T],
    pub(crate) op_codes: &'a mut [u8],
    pub(crate) op_out: &'a mut [u32],
    pub(crate) op_in0: &'a mut [u32],
    pub(crate) op_in1: &'a mut [u32],
    pub(crate) op_aux: &'a mut [u32],
    pub(crate) meta_u32: &'a mut [u32],
    pub(crate) num_vars: usize,
    pub(crate) num_ops: usize,
    pub(crate) num_meta_t: usize,
    pub(crate) num_meta_u32: usize,
}

impl<'a, T: RealField> ReverseTape<'a, T> {
    /// Carves a new [`ReverseTape`] with `cap` from `workspace` with zero heap allocations.
    pub fn new<W: SolverWorkspace + ?Sized>(
        workspace: &'a mut W,
        cap: TapeCapacity,
    ) -> Result<Self, SymbolicError> {
        let mut cursor = workspace.cursor();
        Self::from_cursor(&mut cursor, cap)
    }

    /// Carves a new [`ReverseTape`] from an explicit [`ByteCursor`].
    pub fn from_cursor(
        cursor: &mut ByteCursor<'a>,
        cap: TapeCapacity,
    ) -> Result<Self, SymbolicError> {
        let values = cursor.alloc_slice::<T>(cap.vars)?;
        let adjoints = cursor.alloc_slice::<T>(cap.vars)?;
        let meta_t = cursor.alloc_slice::<T>(cap.meta_scalars)?;
        let op_codes = cursor.alloc_slice::<u8>(cap.ops)?;
        let op_out = cursor.alloc_slice::<u32>(cap.ops)?;
        let op_in0 = cursor.alloc_slice::<u32>(cap.ops)?;
        let op_in1 = cursor.alloc_slice::<u32>(cap.ops)?;
        let op_aux = cursor.alloc_slice::<u32>(cap.ops)?;
        let meta_u32 = cursor.alloc_slice::<u32>(cap.meta_indices)?;

        Ok(Self {
            values,
            adjoints,
            meta_t,
            op_codes,
            op_out,
            op_in0,
            op_in1,
            op_aux,
            meta_u32,
            num_vars: 0,
            num_ops: 0,
            num_meta_t: 0,
            num_meta_u32: 0,
        })
    }

    /// Clears all recorded variables and operations in $O(1)$ without reallocating.
    #[inline]
    pub fn reset(&mut self) {
        self.num_vars = 0;
        self.num_ops = 0;
        self.num_meta_t = 0;
        self.num_meta_u32 = 0;
    }

    /// Zeroes all active adjoint accumulators `0..num_vars`.
    #[inline]
    pub fn zero_grads(&mut self) {
        self.adjoints[..self.num_vars].fill(T::ZERO);
    }

    /// Number of scalar variable slots currently allocated on the tape.
    #[inline]
    #[must_use]
    pub const fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Number of Wengert operations currently recorded on the tape.
    #[inline]
    #[must_use]
    pub const fn num_ops(&self) -> usize {
        self.num_ops
    }

    pub(crate) fn alloc_vars(&mut self, count: usize) -> Result<TapeSlice, SymbolicError> {
        let end = self
            .num_vars
            .checked_add(count)
            .ok_or(SymbolicError::CapacityExceeded {
                required: usize::MAX,
                capacity: self.values.len(),
            })?;
        if end > self.values.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: end,
                capacity: self.values.len(),
            });
        }
        let start = self.num_vars;
        self.adjoints[start..end].fill(T::ZERO);
        self.num_vars = end;
        Ok(TapeSlice {
            start: start as u32,
            len: count as u32,
        })
    }

    pub(crate) fn alloc_meta_t(&mut self, vals: &[T]) -> Result<u32, SymbolicError> {
        let end =
            self.num_meta_t
                .checked_add(vals.len())
                .ok_or(SymbolicError::CapacityExceeded {
                    required: usize::MAX,
                    capacity: self.meta_t.len(),
                })?;
        if end > self.meta_t.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: end,
                capacity: self.meta_t.len(),
            });
        }
        let start = self.num_meta_t;
        self.meta_t[start..end].copy_from_slice(vals);
        self.num_meta_t = end;
        Ok(start as u32)
    }

    pub(crate) fn reserve_meta_t(&mut self, len: usize) -> Result<usize, SymbolicError> {
        let end = self
            .num_meta_t
            .checked_add(len)
            .ok_or(SymbolicError::CapacityExceeded {
                required: usize::MAX,
                capacity: self.meta_t.len(),
            })?;
        if end > self.meta_t.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: end,
                capacity: self.meta_t.len(),
            });
        }
        let start = self.num_meta_t;
        self.meta_t[start..end].fill(T::ZERO);
        self.num_meta_t = end;
        Ok(start)
    }

    pub(crate) fn alloc_meta_u32(&mut self, vals: &[u32]) -> Result<u32, SymbolicError> {
        let end =
            self.num_meta_u32
                .checked_add(vals.len())
                .ok_or(SymbolicError::CapacityExceeded {
                    required: usize::MAX,
                    capacity: self.meta_u32.len(),
                })?;
        if end > self.meta_u32.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: end,
                capacity: self.meta_u32.len(),
            });
        }
        let start = self.num_meta_u32;
        self.meta_u32[start..end].copy_from_slice(vals);
        self.num_meta_u32 = end;
        Ok(start as u32)
    }

    pub(crate) fn push_op(
        &mut self,
        code: u8,
        out: u32,
        in0: u32,
        in1: u32,
        aux: u32,
    ) -> Result<(), SymbolicError> {
        if self.num_ops >= self.op_codes.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: self.num_ops + 1,
                capacity: self.op_codes.len(),
            });
        }
        let idx = self.num_ops;
        self.op_codes[idx] = code;
        self.op_out[idx] = out;
        self.op_in0[idx] = in0;
        self.op_in1[idx] = in1;
        self.op_aux[idx] = aux;
        self.num_ops += 1;
        Ok(())
    }

    /// Pushes a single leaf variable onto the tape.
    pub fn push_input(&mut self, value: T) -> Result<TapeVar, SymbolicError> {
        let s = self.alloc_vars(1)?;
        self.values[s.start as usize] = value;
        Ok(TapeVar(s.start))
    }

    /// Pushes a contiguous slice of leaf variables onto the tape.
    pub fn push_inputs(&mut self, slice: &[T]) -> Result<TapeSlice, SymbolicError> {
        let s = self.alloc_vars(slice.len())?;
        let start = s.start as usize;
        self.values[start..start + slice.len()].copy_from_slice(slice);
        Ok(s)
    }

    /// Reads the primal value of `var`.
    #[inline]
    pub fn value(&self, var: TapeVar) -> Result<T, SymbolicError> {
        if var.index() >= self.num_vars {
            return Err(SymbolicError::InvalidIndex {
                index: var.index(),
                len: self.num_vars,
            });
        }
        Ok(self.values[var.index()])
    }

    /// Reads the primal slice corresponding to `slice`.
    #[inline]
    pub fn values_slice(&self, slice: TapeSlice) -> Result<&[T], SymbolicError> {
        let start = slice.start as usize;
        let end = start + slice.len();
        if end > self.num_vars {
            return Err(SymbolicError::InvalidIndex {
                index: end,
                len: self.num_vars,
            });
        }
        Ok(&self.values[start..end])
    }

    /// Reads the accumulated adjoint $\partial \mathcal{L} / \partial v$ of `var`.
    #[inline]
    pub fn grad(&self, var: TapeVar) -> Result<T, SymbolicError> {
        if var.index() >= self.num_vars {
            return Err(SymbolicError::InvalidIndex {
                index: var.index(),
                len: self.num_vars,
            });
        }
        Ok(self.adjoints[var.index()])
    }

    /// Reads the accumulated adjoint slice corresponding to `slice`.
    #[inline]
    pub fn grad_slice(&self, slice: TapeSlice) -> Result<&[T], SymbolicError> {
        let start = slice.start as usize;
        let end = start + slice.len();
        if end > self.num_vars {
            return Err(SymbolicError::InvalidIndex {
                index: end,
                len: self.num_vars,
            });
        }
        Ok(&self.adjoints[start..end])
    }

    /// Seeds a scalar loss output with `1.0` and sweeps the entire tape in reverse order.
    pub fn backward(&mut self, loss: TapeVar) -> Result<(), SymbolicError> {
        self.zero_grads();
        self.seed_grad(loss, T::ONE)?;
        self.backward_from_seeds()
    }

    /// Adds `seed` into the adjoint accumulator of `var` prior to [`Self::backward_from_seeds`].
    pub fn seed_grad(&mut self, var: TapeVar, seed: T) -> Result<(), SymbolicError> {
        if var.index() >= self.num_vars {
            return Err(SymbolicError::InvalidIndex {
                index: var.index(),
                len: self.num_vars,
            });
        }
        self.adjoints[var.index()] += seed;
        Ok(())
    }

    /// Adds `seeds` into `output_slice`'s adjoint accumulators and runs the reverse pass.
    pub fn backward_with_grad(
        &mut self,
        output_slice: TapeSlice,
        seeds: &[T],
    ) -> Result<(), SymbolicError> {
        if output_slice.len() != seeds.len() {
            return Err(SymbolicError::DimensionMismatch {
                expected: output_slice.len(),
                actual: seeds.len(),
            });
        }
        let start = output_slice.start as usize;
        if start + seeds.len() > self.num_vars {
            return Err(SymbolicError::InvalidIndex {
                index: start + seeds.len(),
                len: self.num_vars,
            });
        }
        self.zero_grads();
        for (i, &g) in seeds.iter().enumerate() {
            self.adjoints[start + i] += g;
        }
        self.backward_from_seeds()
    }

    /// Sweeps all recorded Wengert operations in reverse topological order using current adjoint seeds.
    pub fn backward_from_seeds(&mut self) -> Result<(), SymbolicError> {
        for idx in (0..self.num_ops).rev() {
            let code = self.op_codes[idx];
            let out = self.op_out[idx] as usize;
            let in0 = self.op_in0[idx] as usize;
            let in1 = self.op_in1[idx] as usize;
            let aux = self.op_aux[idx] as usize;
            match code {
                OP_SCALAR_UNARY => {
                    let g = self.adjoints[out];
                    if g != T::ZERO {
                        self.adjoints[in0] += g * self.meta_t[aux];
                    }
                }
                OP_SCALAR_BINARY => {
                    let g = self.adjoints[out];
                    if g != T::ZERO {
                        self.adjoints[in0] += g * self.meta_t[aux];
                        self.adjoints[in1] += g * self.meta_t[aux + 1];
                    }
                }
                OP_ADD_SLICES | OP_RELU_SLICE | OP_LEAKY_RELU_SLICE | OP_LINEAR_COL
                | OP_LINEAR_ROW | OP_MATMUL_COL | OP_MATMUL_ROW | OP_ADD_ROW_BIAS_COL
                | OP_LAYER_NORM => {
                    self.pullback_linalg_op(code, out, in0, in1, aux);
                }
                OP_SOFTMAX => self.pullback_softmax(out, in0, in1),
                OP_VOLUME_RAY_MARCH => self.pullback_volume_ray_march(out, in0, in1, aux),
                OP_GAUSSIAN_SPLAT => self.pullback_gaussian_splat(out, aux),
                _ => return Err(SymbolicError::UnsupportedOperation { op: "tape_opcode" }),
            }
        }
        Ok(())
    }
}
