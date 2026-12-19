# ADR: Complete Iterative Singular Hensel Lifting in `pure_math::number_theory::ambs`

## Status

Accepted (2026-12-19)

## Context

`AmbsDsp::hensels_lifting` in `crates/01_pure/pure_math/src/pure_math/number_theory/ambs.rs` previously aborted lifting whenever `modular_inverse(&(2 * x_n), p)` returned `None`. This dropped valid modular square roots for all singular prime-power moduli:

- Powers of two $2^k$ with $k \ge 2$ (where $2 x_n \equiv 0 \pmod 2$ for every residue), such as $x^2 \equiv 9 \pmod{16}$, $x^2 \equiv 1 \pmod 8$, and $x^2 \equiv 4 \pmod{16}$.
- Odd prime powers $p^k$ ($k \ge 2$) when $p \mid a$, including zero residues $a \equiv 0 \pmod{p^k}$ (e.g., $x^2 \equiv 0 \pmod 9$) and even-valuation nonzero residues (e.g., $x^2 \equiv 9 \pmod{27}$).

Because `AmbsDsp::compute_modular_square_roots` combines prime-power root sets via CRT and `AmbsDsp::search` skips moduli whose root set is empty, singular prime-power factors caused silent omission of valid composite roots (such as modulo $36$ and $72$).

## Decision

1. **Extract private iterative lifting submodule (`ambs/lifting.rs`)**:
   - Move prime-power lifting into `crates/01_pure/pure_math/src/pure_math/number_theory/ambs/lifting.rs`, keeping `ambs.rs` below the 500-line ceiling and every helper function iterative and within the 60-line / 60-statement limits.
   - Normalize arbitrary signed residues $a$ via Euclidean remainder `rem_euc(&p_k)`, reject $p < 2$ with `AmbsError::ModuloError`, and return `[0]` for $k = 0$.
   - Handle zero residues $a \equiv 0 \pmod{p^k}$ by emitting all multiples of $p^{\lceil k/2 \rceil}$ in $[0, p^k)$.
   - Strip the $p$-adic valuation $a \bmod p^k = p^v a'$ iteratively, returning empty when $v$ is odd.
   - Solve coprime $p = 2$ cases directly for $k' \in \{1, 2\}$ and via iterative bit-lifting from $r = 1$ for $k' \ge 3$ (emitting $\{r, 2^{k'-1}-r, 2^{k'-1}+r, 2^{k'}-r\}$ when $a' \equiv 1 \pmod 8$).
   - Solve coprime odd-prime cases with `AmbsDsp::tonelli_shanks` and non-singular Hensel lifting.
   - Expand stripped roots by $p^{v/2}$ with stride $p^{k - v/2}$ in $[0, p^k)$, then sort and deduplicate.
2. **Preserve public API and verification debt caps**:
   - Delegate `AmbsDsp::hensels_lifting` to `lifting::lift_prime_power_roots` without altering any public signatures (`pure_math` is a `Certified` `semver_lock` crate).
   - Annotate `AmbsDsp::hensels_lifting` and private helpers with `#[verified_engine::verified]` and place the single `#[verified_engine::verified(alloc_ok = "batch_alloc")]` on `lift_prime_power_roots`, keeping `pure_math`'s `alloc_ok` count unchanged.
   - Sort and deduplicate CRT-recombined roots in `AmbsDsp::compute_modular_square_roots`.

## Consequences

- `AmbsDsp::hensels_lifting` and `AmbsDsp::compute_modular_square_roots` return complete, canonically sorted, deduplicated root sets for all singular and non-singular prime-power and composite moduli.
- All public `api_baseline` signatures, `verification_debt.toml` caps, `verified_engine` constraints, and `wasm32-unknown-unknown` compatibility remain intact.
