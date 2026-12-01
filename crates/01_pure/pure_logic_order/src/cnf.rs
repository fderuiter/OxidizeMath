// [cite:pure_logic_order]
//! Slice-backed Conjunctive Normal Form (CNF), Tseitin transformation, and pigeonhole encodings.

use crate::error::{LogicOrderError, LogicResult};
use crate::prop_ast::{PropId, PropNode};

/// Signed propositional literal (`+(var + 1)` for positive `x_var`, `-(var + 1)` for $\neg x_{\text{var}}$).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Lit(i32);

impl Lit {
    /// Positive literal $x_{\text{var}}$ for `0`-indexed variable `var`.
    #[must_use]
    pub const fn pos(var: u32) -> Self {
        Self((var as i32) + 1)
    }

    /// Negative literal $\neg x_{\text{var}}$ for `0`-indexed variable `var`.
    #[must_use]
    pub const fn neg(var: u32) -> Self {
        Self(-((var as i32) + 1))
    }

    /// Constructs a [`Lit`] from non-zero signed DIMACS integer (`1`-indexed magnitude).
    pub const fn from_dimacs(raw: i32) -> LogicResult<Self> {
        if raw == 0 || raw == i32::MIN {
            Err(LogicOrderError::InvalidClauseLiteral)
        } else {
            Ok(Self(raw))
        }
    }

    /// Zero-based variable index.
    #[must_use]
    pub const fn var_index(self) -> usize {
        (self.0.unsigned_abs() as usize) - 1
    }

    /// Returns `true` if this literal has positive polarity.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.0 > 0
    }

    /// Negated literal $\neg \ell$.
    #[must_use]
    pub const fn negated(self) -> Self {
        Self(-self.0)
    }

    /// Dense watch-list slot index (`2 * var + (0 if pos else 1)`).
    #[must_use]
    pub const fn code(self) -> usize {
        let v = self.var_index() * 2;
        if self.0 > 0 { v } else { v + 1 }
    }
}

/// Immutable slice-backed Conjunctive Normal Form formula.
#[derive(Clone, Copy, Debug)]
pub struct CnfView<'a> {
    num_vars: usize,
    clause_offsets: &'a [usize],
    literals: &'a [Lit],
}

impl<'a> CnfView<'a> {
    /// Validates CSR-style clause offsets and variable bounds for a CNF formula.
    pub fn new(
        num_vars: usize,
        clause_offsets: &'a [usize],
        literals: &'a [Lit],
    ) -> LogicResult<Self> {
        if clause_offsets.is_empty() || clause_offsets[0] != 0 {
            return Err(LogicOrderError::InvalidClauseLiteral);
        }
        let last = clause_offsets[clause_offsets.len() - 1];
        if last > literals.len() {
            return Err(LogicOrderError::InvalidClauseLiteral);
        }
        for pair in clause_offsets.windows(2) {
            if pair[0] > pair[1] {
                return Err(LogicOrderError::InvalidClauseLiteral);
            }
        }
        for &lit in &literals[..last] {
            if lit.0 == 0 {
                return Err(LogicOrderError::InvalidClauseLiteral);
            }
            if lit.var_index() >= num_vars {
                return Err(LogicOrderError::InvalidVariable {
                    var: lit.var_index() as u32,
                    max_vars: num_vars,
                });
            }
        }
        Ok(Self {
            num_vars,
            clause_offsets,
            literals: &literals[..last],
        })
    }

    /// Declared number of propositional variables.
    #[must_use]
    pub const fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Number of clauses in the conjunction.
    #[must_use]
    pub const fn num_clauses(&self) -> usize {
        self.clause_offsets.len() - 1
    }

    /// Total literal occurrences across all clauses.
    #[must_use]
    pub const fn total_literals(&self) -> usize {
        self.literals.len()
    }

    pub(crate) const fn clause_start(&self, idx: usize) -> usize {
        self.clause_offsets[idx]
    }

    pub(crate) const fn clause_end(&self, idx: usize) -> usize {
        self.clause_offsets[idx + 1]
    }

    /// Returns the literal slice of clause `idx`.
    pub fn clause(&self, idx: usize) -> LogicResult<&'a [Lit]> {
        if idx >= self.num_clauses() {
            return Err(LogicOrderError::DimensionMismatch {
                expected: self.num_clauses(),
                actual: idx,
            });
        }
        Ok(&self.literals[self.clause_offsets[idx]..self.clause_offsets[idx + 1]])
    }

    /// Evaluates the CNF formula under `assignment`.
    pub fn eval(&self, assignment: &[bool]) -> LogicResult<bool> {
        if assignment.len() < self.num_vars {
            return Err(LogicOrderError::DimensionMismatch {
                expected: self.num_vars,
                actual: assignment.len(),
            });
        }
        for c in 0..self.num_clauses() {
            let lits = &self.literals[self.clause_offsets[c]..self.clause_offsets[c + 1]];
            let sat = lits.iter().any(|&lit| {
                let val = assignment[lit.var_index()];
                if lit.is_positive() { val } else { !val }
            });
            if !sat {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Zero-allocation CNF clause writer over caller-provided offset and literal slices.
#[derive(Debug)]
pub struct CnfBuilder<'a> {
    clause_offsets: &'a mut [usize],
    literals: &'a mut [Lit],
    clause_count: usize,
    lit_count: usize,
}

impl<'a> CnfBuilder<'a> {
    /// Initializes a builder; `clause_offsets` must have length at least `1`.
    pub fn new(clause_offsets: &'a mut [usize], literals: &'a mut [Lit]) -> LogicResult<Self> {
        if clause_offsets.is_empty() {
            return Err(LogicOrderError::ArenaCapacityExceeded { capacity: 0 });
        }
        clause_offsets[0] = 0;
        Ok(Self {
            clause_offsets,
            literals,
            clause_count: 0,
            lit_count: 0,
        })
    }

    /// Appends a clause `lits` to the CNF formula.
    pub fn add_clause(&mut self, lits: &[Lit]) -> LogicResult<()> {
        if self.clause_count + 1 >= self.clause_offsets.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.clause_offsets.len() - 1,
            });
        }
        if self.lit_count + lits.len() > self.literals.len() {
            return Err(LogicOrderError::ArenaCapacityExceeded {
                capacity: self.literals.len(),
            });
        }
        self.literals[self.lit_count..self.lit_count + lits.len()].copy_from_slice(lits);
        self.lit_count += lits.len();
        self.clause_count += 1;
        self.clause_offsets[self.clause_count] = self.lit_count;
        Ok(())
    }

    /// Finalizes the populated slices into a validated [`CnfView`].
    pub fn finish(&'a self, num_vars: usize) -> LogicResult<CnfView<'a>> {
        CnfView::new(
            num_vars,
            &self.clause_offsets[..=self.clause_count],
            &self.literals[..self.lit_count],
        )
    }
}

fn emit_gate_clauses(
    node: PropNode,
    out: Lit,
    node_lits: &[Lit],
    b: &mut CnfBuilder<'_>,
) -> LogicResult<()> {
    match node {
        PropNode::Const(true) => b.add_clause(&[out]),
        PropNode::Const(false) => b.add_clause(&[out.negated()]),
        PropNode::Var(_) | PropNode::Not(_) => Ok(()),
        PropNode::And(x, y) => {
            let (lx, ly) = (node_lits[x.0 as usize], node_lits[y.0 as usize]);
            b.add_clause(&[out.negated(), lx])?;
            b.add_clause(&[out.negated(), ly])?;
            b.add_clause(&[out, lx.negated(), ly.negated()])
        }
        PropNode::Or(x, y) => {
            let (lx, ly) = (node_lits[x.0 as usize], node_lits[y.0 as usize]);
            b.add_clause(&[lx.negated(), out])?;
            b.add_clause(&[ly.negated(), out])?;
            b.add_clause(&[out.negated(), lx, ly])
        }
        PropNode::Implies(x, y) => {
            let (lx, ly) = (node_lits[x.0 as usize], node_lits[y.0 as usize]);
            b.add_clause(&[lx, out])?;
            b.add_clause(&[ly.negated(), out])?;
            b.add_clause(&[out.negated(), lx.negated(), ly])
        }
        PropNode::Iff(x, y) => {
            let (lx, ly) = (node_lits[x.0 as usize], node_lits[y.0 as usize]);
            b.add_clause(&[out.negated(), lx.negated(), ly])?;
            b.add_clause(&[out.negated(), lx, ly.negated()])?;
            b.add_clause(&[out, lx.negated(), ly.negated()])?;
            b.add_clause(&[out, lx, ly])
        }
        PropNode::Xor(x, y) => {
            let (lx, ly) = (node_lits[x.0 as usize], node_lits[y.0 as usize]);
            b.add_clause(&[out.negated(), lx, ly])?;
            b.add_clause(&[out.negated(), lx.negated(), ly.negated()])?;
            b.add_clause(&[out, lx.negated(), ly])?;
            b.add_clause(&[out, lx, ly.negated()])
        }
    }
}

/// Converts a propositional DAG rooted at `root` into an equisatisfiable CNF via Tseitin encoding.
///
/// `node_lits_scratch` must have length `>= (root.0 as usize) + 1`. Returns total variable count
/// (`base_vars` plus allocated Tseitin gate variables).
pub fn tseitin_to_cnf(
    nodes: &[PropNode],
    root: PropId,
    base_vars: usize,
    node_lits_scratch: &mut [Lit],
    builder: &mut CnfBuilder<'_>,
) -> LogicResult<usize> {
    let r = root.0 as usize;
    if r >= nodes.len() {
        return Err(LogicOrderError::InvalidNodeId {
            id: root.0,
            count: nodes.len(),
        });
    }
    if node_lits_scratch.len() <= r {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: r + 1,
            available: node_lits_scratch.len(),
        });
    }
    let mut next_var = base_vars as u32;
    for i in 0..=r {
        match nodes[i] {
            PropNode::Var(v) => {
                if (v as usize) >= base_vars {
                    return Err(LogicOrderError::InvalidVariable {
                        var: v,
                        max_vars: base_vars,
                    });
                }
                node_lits_scratch[i] = Lit::pos(v);
            }
            PropNode::Not(a) => {
                let ai = a.0 as usize;
                if ai >= i {
                    return Err(LogicOrderError::InvalidNodeId {
                        id: a.0,
                        count: nodes.len(),
                    });
                }
                node_lits_scratch[i] = node_lits_scratch[ai].negated();
            }
            other => {
                let gate = Lit::pos(next_var);
                next_var += 1;
                node_lits_scratch[i] = gate;
                emit_gate_clauses(other, gate, &node_lits_scratch[..i], builder)?;
            }
        }
    }
    builder.add_clause(&[node_lits_scratch[r]])?;
    Ok(next_var as usize)
}

/// Encodes the propositional pigeonhole principle $\mathrm{PHP}(\text{pigeons}, \text{holes})$ into `builder`.
///
/// Returns the number of variables (`pigeons * holes`), unsatisfactory whenever `pigeons > holes`.
pub fn encode_pigeonhole(
    pigeons: usize,
    holes: usize,
    row_scratch: &mut [Lit],
    builder: &mut CnfBuilder<'_>,
) -> LogicResult<usize> {
    if row_scratch.len() < holes {
        return Err(LogicOrderError::ScratchCapacityExceeded {
            required: holes,
            available: row_scratch.len(),
        });
    }
    for i in 0..pigeons {
        for (j, slot) in row_scratch.iter_mut().take(holes).enumerate() {
            *slot = Lit::pos((i * holes + j) as u32);
        }
        builder.add_clause(&row_scratch[..holes])?;
    }
    for j in 0..holes {
        for i1 in 0..pigeons {
            for i2 in (i1 + 1)..pigeons {
                let v1 = (i1 * holes + j) as u32;
                let v2 = (i2 * holes + j) as u32;
                builder.add_clause(&[Lit::neg(v1), Lit::neg(v2)])?;
            }
        }
    }
    Ok(pigeons * holes)
}
