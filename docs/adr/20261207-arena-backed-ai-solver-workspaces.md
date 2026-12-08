# ADR 20261207: Arena-Backed AI Solver Workspaces and Zero-Allocation `*_into` Kernels

## Status
Accepted (2026-12-07)

## Context

Solvers across `crates/03_domains/domain_ai` exhibited four classes of correctness and runtime-verification failures:

1. **REINFORCE critic divergence and unchecked grid indexing:** `flush_reinforce_episode_in_place` summed every-visit critic updates against frozen `state_values` without visit-count normalization, causing `|V(s)|` to diverge to `±Inf` on dense switchback mazes (`grid_world_labyrinth_maze`, `learning_rate = 0.25`). Meanwhile, `step_tabular_q_into` and `step_softmax_pg_into` flattened coordinates with `ws.width` without validating `mdp` vs. `ws` dimensions, and `#[verified]` `compute_softmax_pg_delta` called `Vec`-allocating `policy_gradient_step`.
2. **1D binary MLP gradient freeze and shape panics:** `TrainingLoop` applied categorical softmax to 1D logits (`z.len() == 1`), causing `cross_entropy_softmax_prime` to return `[0.0]` and freezing scalar-output MLPs (`TwoLayerMLP::new(2, 4, 1)`). Additionally, `train_step` called `model.forward(x)` before validating `x.len()`, panicking on mismatched inputs, and lacked an `OwnedByteArena`-backed zero-allocation workspace.
3. **Heap-allocating `#[verified]` calibration adapters:** `evaluate_binary_classifier`, `fit_and_apply_platt`, and `fit_temperature_matrix` in `calibration.rs` allocated `Vec`/`DVector` scratch buffers while carrying `#[verified]` attributes, aborting under `VerifiedEngine::run_verified`.
4. **Self-calibration Equation (4) drift and `HashMap` allocations:** `calculate_target_distribution` divided log-scores `ln(s)` by temperature rather than raw scores `exp((s - max_s) / temperature)` per Equation (4) of `papers/self_calibration_paper.tex` and Guo et al. (2017). `calculate_answer_entropy` counted unweighted answer frequencies in a `HashMap`, distorting entropy when zero-probability responses were appended and aborting under `VerifiedEngine::run_verified`.

## Decision

1. **Reinforcement learning arena & visit-normalized critic baseline:**
   - Reserve a `visit_count_buf: ArenaRegion<u32>` region inside `DenseRlWorkspace`'s `OwnedByteArena` and normalize per-state critic deltas by visit count in `flush_reinforce_episode_in_place` per Sutton & Barto (2018).
   - Add fallible `#[verified]` `try_step_tabular_q_into` and `try_step_softmax_pg_into` returning `Err(AIError::Math(MathError::DimensionMismatch { .. }))` on mismatched grids, and guard infallible `step_tabular_q_into` / `step_softmax_pg_into` so they never panic.
   - Add `#[verified]` `policy_gradient_step_into`, compute `compute_softmax_pg_delta` on 4-element `[f64; 4]` stack arrays, and keep `#[verified]` strictly on zero-allocation slice kernels (`select_action_into`, `policy_gradient_step_into`, `state_value_bellman_slice`, `action_value_bellman_equation`, `bellman_optimality_value_slice`), removing `#[verified]` from outer `Vec`-allocating wrappers.

2. **MLP arena workspace, 1D binary dispatch, and input shape validation:**
   - Add defaulted `Trainable::input_dim(&self) -> Option<usize>` in `pure_math` and implement it on `TwoLayerMLP` along with `input_dim`, `hidden_dim`, `output_dim`, and `try_forward`.
   - Validate `x.len()` against `model.input_dim()` before calling `forward` in `TrainingLoop::train_step`, returning `OptimizationError::DimensionMismatch`.
   - Add `#[verified]` `binary_cross_entropy_logit_prime` in `optimization.rs` and dispatch 1D logits (`z.len() == 1`) through `sigmoid` and `binary_cross_entropy_logit_prime` while preserving softmax for multiclass outputs.
   - Add `OwnedByteArena`-backed `MlpWorkspace` with `#[verified]` `predict_into` and `train_step_into` in `deep_learning_theory/cycle.rs`.

3. **Zero-allocation supervised calibration workspace:**
   - Add `OwnedByteArena`-backed `CalibrationWorkspace` and `#[verified]` `evaluate_binary_classifier_into`, `apply_platt_into`, and `fit_temperature_matrix_into` in `calibration.rs`, removing `#[verified]` from outer allocating adapters.

4. **Exact Equation (4) self-calibration & `SelfCalibrationWorkspace`:**
   - Weight `calculate_answer_entropy` by normalized response probabilities without `HashMap` (zero heap allocations, invariant to zero-probability answers).
   - Replace log-score division with `exp((s - max_s) / temperature)` in `self_calibration/training.rs`.
   - Add `OwnedByteArena`-backed `SelfCalibrationWorkspace` and `#[verified]` `calculate_soft_self_consistency_scores_into`, `calculate_target_distribution_into`, and `calculate_kl_divergence_loss_into`.

## Consequences

- **Positive:** All `#[verified]` kernels in `domain_ai` execute inside `VerifiedEngine::run_verified` with zero heap allocations and zero `opt_out` debt in `verification_whitelist.toml`.
- **Positive:** `DenseRlWorkspace` remains finite across 500+ episodes on dense switchback mazes, 1D binary MLPs train cleanly under `SGD` and `Adam`, mismatched inputs return typed errors instead of panicking, and self-calibration matches Equation (4) and Guo et al. (2017).
- **Neutral:** All existing public signatures in `apps/unified_verification/api_baseline/domain_ai.json` and `pure_math.json` are preserved; new additive `*_into` kernels and workspace types are recorded in the regenerated API baseline shards.
