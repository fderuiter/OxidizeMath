# ADR 20261130: Enforce Explicit Macro Contracts, Integer Range Bounds, and AST Maturity Parity

## Status

Accepted

## Context

Prior to this decision, several procedural macro and static verification contracts across [`verified_engine_macros`](../../crates/00_foundation/verified_engine_macros/Cargo.toml), [`oxidize_core`](../../crates/01_core/oxidize_core/Cargo.toml), and [`math_explorer_gui`](../../apps/math_explorer_gui/Cargo.toml) permitted silent fallbacks or incomplete AST coverage:

1. **Silent Defaults and Integer Range Gaps in `#[derive(Theory)]`**: `theory_bounds.rs` silently omitted unannotated struct fields from `theory_parameters()`, substituted `[0.0, 1.0]` and `0.1` defaults when bound keys were omitted, and accepted fractional or out-of-range bounds on integer fields without compile-time checks, while `theory.rs` left `description`, `citation`, and `equation` optional or unimplemented.
2. **One-Way `MaturityTier` Audits**: `TheoryDescribable::maturity_tier()` defaults to `MaturityTier::Experimental` under the `0.4.0` SemVer baseline, while `oxidize_core::traceability::qualification` checked only upward spoofing (`*item_tier > enclosing_tier`), allowing 16 of 20 workspace `#[derive(Theory)]` models to omit `maturity` and report `Experimental` at runtime and forcing `math_explorer_gui` to discard `Some(MaturityTier::Experimental)` outside `climate` and `favoritism`.
3. **Compound Assignments, Closures, and Qualified Self-Calls in `#[verified]`**: `ExprCounter` omitted all 10 compound assignment operators (`+=` through `>>=`) and counted expression-body closures statically at definition time while capturing `__ve_active` inside block closures (preventing coercion to `fn` pointers), and `DeepAstVisitor` missed parenthesized callees and qualified `TypeName::fn_name`, `<TypeName>::fn_name`, `<TypeName as Trait>::fn_name`, and `self::fn_name` direct recursion.
4. **LaTeX Comment, Environment Nesting, and Operator Parity Gaps in `#[embed_theory]`**: `embed_theory.rs` matched `%`-commented `\label` tags, used non-nesting `rfind("\\begin{")` (failing on outer `table` environments containing inner `tabular` blocks), and left `gather[*]`/`multline[*]`/`subequations` unfenced, while `latex_parser.rs` scanned prose hyphens and summation/integral bounds outside math delimiters and `semantic_integrity.rs` mapped bitwise XOR (`^`) to `MathOp::Pow`.

## Decision

1. **Explicit `#[derive(Theory)]` Metadata and Integer Range Contracts**:
   - Require non-empty `description` and `citation` plus optional non-empty `equation` (generating `theory_latex_equation`) in [`crates/00_foundation/verified_engine_macros/src/theory.rs`](../../crates/00_foundation/verified_engine_macros/src/theory.rs), and require every named struct field to declare either `#[theory(skip)]` or all three `min`, `max`, and `step` keys in [`crates/00_foundation/verified_engine_macros/src/theory_bounds.rs`](../../crates/00_foundation/verified_engine_macros/src/theory_bounds.rs).
   - Extend internal `TheoryNumeric` implementations with `MIN`, `MAX`, and `IS_INTEGER` constants across all 14 primitive numeric types without `as` casts, emitting `const` assertions spanned to each field's type token to reject out-of-range or fractional integer bounds at compile time while preserving `0.4.0` `TheoryDescribable` SemVer signatures.

2. **Exact `MaturityTier` Parity Across Workspace Models and GUI Badges**:
   - Extend [`crates/01_core/oxidize_core/src/ast_visitor/maturity.rs`](../../crates/01_core/oxidize_core/src/ast_visitor/maturity.rs) and [`crates/01_core/oxidize_core/src/traceability/qualification.rs`](../../crates/01_core/oxidize_core/src/traceability/qualification.rs) so `check-maturity` requires explicit `maturity = "..."` on all workspace `#[derive(Theory)]` structs and enforces exact parity (`item_tier == enclosing_tier`) with [`traceability.toml`](../../traceability.toml).
   - Annotate all 20 workspace `#[derive(Theory)]` models (`2 Experimental`, `14 Validated`, `4 Certified`) and honor `Some(MaturityTier::Experimental)` directly in [`apps/math_explorer_gui/src/framework/maturity_badge.rs`](../../apps/math_explorer_gui/src/framework/maturity_badge.rs).

3. **Accurate `#[verified]` Complexity Counters, Non-Capturing Closures, and Recursion Checks**:
   - Extract [`crates/00_foundation/verified_engine_macros/src/verified_closure.rs`](../../crates/00_foundation/verified_engine_macros/src/verified_closure.rs) to count `AddAssign` through `ShrAssign`, skip `Expr::Closure` in outer statement passes, wrap expression-body closures into blocks, and call `verified_engine::metrics::increment_arithmetic` and `increment_memory_loads` directly inside closures without capturing `__ve_active`.
   - Extract [`crates/00_foundation/verified_engine_macros/src/verified_recursion.rs`](../../crates/00_foundation/verified_engine_macros/src/verified_recursion.rs) to unwrap parenthesized/grouped callees and receivers, resolve enclosing `impl` self-type identifiers, and reject `TypeName::fn_name`, `<TypeName>::fn_name`, `<TypeName as Trait>::fn_name`, and `self::fn_name` direct recursion unless `allow_recursion` or `opt_out` is specified.

4. **Balanced LaTeX Extraction and Math-Scoped Operator Parity in `#[embed_theory]`**:
   - Extract [`crates/00_foundation/verified_engine_macros/src/embed_latex.rs`](../../crates/00_foundation/verified_engine_macros/src/embed_latex.rs) to strip unescaped `%` comments, resolve innermost balanced `\begin{...}...\end{...}` spans enclosing `\label{...}`, and fence `gather[*]`, `multline[*]`, and `subequations` as display math.
   - Restrict [`crates/00_foundation/verified_engine_macros/src/latex_parser.rs`](../../crates/00_foundation/verified_engine_macros/src/latex_parser.rs) to active math delimiters while ignoring summation, product, integral, and limit bounds, and update [`crates/00_foundation/verified_engine_macros/src/semantic_integrity.rs`](../../crates/00_foundation/verified_engine_macros/src/semantic_integrity.rs) to remove `BinOp::BitXor` from `MathOp::Pow` and recognize compound assignments plus `powi`, `powf`, `powu`, `mul_add`, `sqrt`, and `exp`.

## Consequences

- **Positive**: All 20 workspace `#[derive(Theory)]` models expose complete parameter bounds or explicit `skip` markers and return `traceability.toml`-aligned `MaturityTier` values enforced by `check-maturity`, while `#[verified]` and `#[embed_theory]` maintain accurate runtime counters, `fn`-pointer closure coercion, NASA Rule 1 recursion enforcement, and math-scoped LaTeX operator verification.
- **Neutral**: Preserves all public `TheoryDescribable` trait signatures in [`apps/unified_verification/api_baseline.json`](../../apps/unified_verification/api_baseline.json), adds zero external dependencies, and keeps every Rust source file at 500 lines or fewer.
