// [cite:cs]
//! Arena-backed `DFA`/`NFA` simulation, epsilon-closure, and product emptiness checking.

use crate::cs::CsScratch;
use crate::error::FormalVerificationError;

/// Transition label for an [`NfaTransition`], separating $\varepsilon$-moves from the full
/// `0..=u16::MAX` input alphabet at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NfaSymbol {
    /// Spontaneous $\varepsilon$-transition consuming no input symbol.
    Epsilon,
    /// Concrete 16-bit input symbol across the full `0..=u16::MAX` alphabet.
    Literal(u16),
}

/// Borrowed Deterministic Finite Automaton (DFA) over a dense transition table.
#[derive(Clone, Copy, Debug)]
pub struct DfaView<'a> {
    /// Number of states `0..num_states`.
    pub num_states: usize,
    /// Alphabet size `0..alphabet_size`.
    pub alphabet_size: usize,
    /// Initial state index.
    pub start: usize,
    /// Dense row-major transition table (`transitions[s * alphabet_size + sym]`).
    pub transitions: &'a [usize],
    /// Accepting state flags (`accepting[s] != 0` means accepting).
    pub accepting: &'a [u8],
}

/// Directed NFA transition `(from, symbol, to)` labeled by [`NfaSymbol`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NfaTransition {
    /// Source state index.
    pub from: usize,
    /// Typed input symbol or [`NfaSymbol::Epsilon`].
    pub symbol: NfaSymbol,
    /// Target state index.
    pub to: usize,
}

/// Borrowed Nondeterministic Finite Automaton (NFA) over a flat transition list.
#[derive(Clone, Copy, Debug)]
pub struct NfaView<'a> {
    /// Number of states `0..num_states`.
    pub num_states: usize,
    /// Initial state index.
    pub start: usize,
    /// Transition list.
    pub transitions: &'a [NfaTransition],
    /// Accepting state flags (`accepting[s] != 0` means accepting).
    pub accepting: &'a [u8],
}

#[verified_engine::verified]
fn validate_dfa(dfa: &DfaView<'_>) -> Result<(), FormalVerificationError> {
    if dfa.num_states == 0 || dfa.alphabet_size == 0 || dfa.start >= dfa.num_states {
        return Err(FormalVerificationError::InvalidParameter {
            name: "dfa",
            reason: "requires non-empty states, alphabet, and valid start state",
        });
    }
    if dfa.transitions.len() != dfa.num_states * dfa.alphabet_size
        || dfa.accepting.len() != dfa.num_states
    {
        return Err(FormalVerificationError::InvalidParameter {
            name: "dfa_tables",
            reason: "transition or accepting slice length mismatch",
        });
    }
    for &next in dfa.transitions {
        if next >= dfa.num_states {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: next,
                limit: dfa.num_states,
            });
        }
    }
    assert!(dfa.start < dfa.num_states, "start state in bounds");
    Ok(())
}

/// Simulates a [`DfaView`] on `input` symbols with zero heap allocations.
///
/// # Errors
/// Returns [`FormalVerificationError`] if `dfa` is malformed or any symbol exceeds `alphabet_size`.
#[verified_engine::verified]
pub fn dfa_accepts(dfa: &DfaView<'_>, input: &[usize]) -> Result<bool, FormalVerificationError> {
    validate_dfa(dfa)?;
    let mut state = dfa.start;
    for &sym in input {
        if sym >= dfa.alphabet_size {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: sym,
                limit: dfa.alphabet_size,
            });
        }
        state = dfa.transitions[state * dfa.alphabet_size + sym];
    }
    assert!(state < dfa.num_states, "final state in bounds");
    Ok(dfa.accepting[state] != 0)
}

/// Checks whether the language $L(\text{dfa})$ is empty via BFS reachability inside [`CsScratch`].
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed DFA or insufficient scratch space.
#[verified_engine::verified]
pub fn dfa_is_empty_in_place(
    dfa: &DfaView<'_>,
    scratch: &mut CsScratch,
) -> Result<bool, FormalVerificationError> {
    validate_dfa(dfa)?;
    let mut cur = scratch.cursor();
    let visited = cur.alloc_slice::<u8>(dfa.num_states)?;
    let queue = cur.alloc_slice::<usize>(dfa.num_states)?;
    visited[dfa.start] = 1;
    queue[0] = dfa.start;
    let mut head = 0_usize;
    let mut tail = 1_usize;

    while head < tail {
        let s = queue[head];
        head += 1;
        if dfa.accepting[s] != 0 {
            return Ok(false);
        }
        for sym in 0..dfa.alphabet_size {
            let next = dfa.transitions[s * dfa.alphabet_size + sym];
            if visited[next] == 0 {
                visited[next] = 1;
                queue[tail] = next;
                tail += 1;
            }
        }
    }
    assert!(
        head == tail && tail <= dfa.num_states,
        "BFS exhausted reachable states"
    );
    Ok(true)
}

/// Checks whether the intersection language $L(A) \cap L(B)$ of two DFAs over the same alphabet is empty.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed DFAs, mismatched alphabets, or insufficient scratch.
#[verified_engine::verified]
pub fn dfa_product_empty_in_place(
    dfa_a: &DfaView<'_>,
    dfa_b: &DfaView<'_>,
    scratch: &mut CsScratch,
) -> Result<bool, FormalVerificationError> {
    validate_dfa(dfa_a)?;
    validate_dfa(dfa_b)?;
    if dfa_a.alphabet_size != dfa_b.alphabet_size {
        return Err(FormalVerificationError::InvalidParameter {
            name: "alphabet_size",
            reason: "product emptiness requires identical alphabets",
        });
    }
    let total = dfa_a.num_states * dfa_b.num_states;
    let mut cur = scratch.cursor();
    let visited = cur.alloc_slice::<u8>(total)?;
    let queue = cur.alloc_slice::<usize>(total)?;
    let start_pair = dfa_a.start * dfa_b.num_states + dfa_b.start;
    visited[start_pair] = 1;
    queue[0] = start_pair;
    let mut head = 0_usize;
    let mut tail = 1_usize;

    while head < tail {
        let pair = queue[head];
        head += 1;
        let sa = pair / dfa_b.num_states;
        let sb = pair % dfa_b.num_states;
        if dfa_a.accepting[sa] != 0 && dfa_b.accepting[sb] != 0 {
            return Ok(false);
        }
        for sym in 0..dfa_a.alphabet_size {
            let na = dfa_a.transitions[sa * dfa_a.alphabet_size + sym];
            let nb = dfa_b.transitions[sb * dfa_b.alphabet_size + sym];
            let next_pair = na * dfa_b.num_states + nb;
            if visited[next_pair] == 0 {
                visited[next_pair] = 1;
                queue[tail] = next_pair;
                tail += 1;
            }
        }
    }
    assert!(head == tail && tail <= total, "product BFS completed");
    Ok(true)
}

#[verified_engine::verified]
fn epsilon_closure(nfa: &NfaView<'_>, active: &mut [u8]) {
    assert!(active.len() == nfa.num_states, "active set length");
    for _pass in 0..nfa.num_states {
        let mut changed = false;
        for tr in nfa.transitions {
            if tr.symbol == NfaSymbol::Epsilon && active[tr.from] != 0 && active[tr.to] == 0 {
                active[tr.to] = 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    assert!(active.iter().all(|&b| b <= 1), "boolean active flags");
}

/// Simulates an [`NfaView`] with $\varepsilon$-closures and subset stepping inside [`CsScratch`]
/// with zero dynamic heap allocations.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed NFA indices or insufficient scratch space.
#[verified_engine::verified]
pub fn nfa_accepts_in_place(
    nfa: &NfaView<'_>,
    input: &[u16],
    scratch: &mut CsScratch,
) -> Result<bool, FormalVerificationError> {
    if nfa.num_states == 0 || nfa.start >= nfa.num_states || nfa.accepting.len() != nfa.num_states {
        return Err(FormalVerificationError::InvalidParameter {
            name: "nfa",
            reason: "requires non-empty states, valid start, and matching accepting slice",
        });
    }
    for tr in nfa.transitions {
        if tr.from >= nfa.num_states || tr.to >= nfa.num_states {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: tr.from.max(tr.to),
                limit: nfa.num_states,
            });
        }
    }
    let mut cur = scratch.cursor();
    let current = cur.alloc_slice::<u8>(nfa.num_states)?;
    let next = cur.alloc_slice::<u8>(nfa.num_states)?;
    current[nfa.start] = 1;
    epsilon_closure(nfa, current);

    for &sym in input {
        next.fill(0);
        for tr in nfa.transitions {
            if tr.symbol == NfaSymbol::Literal(sym) && current[tr.from] != 0 {
                next[tr.to] = 1;
            }
        }
        current.copy_from_slice(next);
        epsilon_closure(nfa, current);
    }
    let accepted = (0..nfa.num_states).any(|s| current[s] != 0 && nfa.accepting[s] != 0);
    assert!(current.len() == nfa.num_states, "state set preserved");
    Ok(accepted)
}
