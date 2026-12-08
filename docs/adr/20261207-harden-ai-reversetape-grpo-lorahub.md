# ADR 20261207: Harden AI ReverseTape Solvers, Transformer/Diffusion Numerics, GRPO, and LoRAHub

## Status

Accepted

## Context

Core AI workflows in [`domain_ai`](../../crates/03_domains/domain_ai/README.md) exhibited numerical, initialization, and API safety defects across four subsystems:

1. **Zero-Initialized Transformer Weights and Missing Primitives (`ai::transformer`)**: `MultiHeadAttention::try_new` and `FeedForward::new` initialized projection matrices to zeros, `LayerNorm::forward_impl` indexed `gamma`/`beta` without column shape validation, `Transformer` lacked a unified constructor and `forward` method, `record_mha_on_tape_masked` was private without head/dimension guards, and foundational `RMSNorm`, `RoPE`, and `BpeTokenizer` primitives were absent (leaving `TokenizationTool::use_subword` wired to `CharTokenizer`).
2. **Diffusion Schedule Panics and Missing Reverse Samplers (`ai::sds`)**: `sample_timestep_with_rng`, `NoiseSchedule::new`, and `NoiseSchedule::get_scales` panicked on `timesteps == 0` and produced `NaN` (`0.0 / 0.0`) at `timesteps == 1`, while `sds::diffusion` lacked DDPM and DDIM reverse-step samplers and `DifferentiableNeRF` omitted a fallible `try_backward` trait method.
3. **GRPO Probability Underflow, Horizon Division, and BLEU Collapse (`ai::grpo`)**: `clipped_surrogate_objective` divided raw probabilities without slice-length validation or unbiased KL regularization, `GrpoController` divided cumulative trajectory log-likelihood by `ROLLOUT_HORIZON` before exponentiating, and `grpo::metrics` used deduplicated `HashSet` n-grams without smoothing (collapsing 2-word candidates to `0.0`).
4. **LoRAHub Key Drops and Solver Strategy Mismatch (`ai::lorahub`)**: `LinearCombinationStrategy::combine` silently dropped extra keys in `modules[1..]`, `optimize_weights_nelder_mead` bypassed `self.combine` during simplex evaluation, and no low-rank `(A, B)` composition helper existed per Huang et al. (2023).

## Decision

1. **Deterministic Transformer Initialization, Shape Guards, and Modern Primitives (`domain_ai::ai::transformer`)**:
   - Initialize `MultiHeadAttention` weights with deterministic Xavier scaling and `FeedForward` weights with deterministic He/Xavier scaling via `OxidizeRng`.
   - Add `LayerNorm::try_from_params` and `LayerNorm::try_forward` with column shape validation while preserving population variance per Ba, Kiros, and Hinton (2016).
   - Export `record_mha_on_tape_masked` and add head/dimension guards in `tape_grad.rs` while keeping zero-allocation `SolverWorkspace` sweeps.
   - Add `Transformer::try_new`, `Transformer::new`, `Transformer::causal_mask`, unified `Transformer::forward`, `RMSNorm`, `RoPE`, and `BpeTokenizer`, wiring `apps/math_explorer_gui/src/tabs/ai/tokenization.rs` `use_subword` to `BpeTokenizer`.
2. **Fallible NeRF Differentiation and Diffusion Reverse Samplers (`domain_ai::ai::sds`)**:
   - Add `DifferentiableNeRF::try_backward` returning `Result<DMatrix<f64>, AIError>` and implement it on `VolumetricRadianceNeRF`.
   - Guard `sample_timestep_with_rng`, `NoiseSchedule::new`/`try_new`, and `get_scales`/`try_get_scales` against `timesteps == 0` and `timesteps == 1`, and add `try_ddpm_reverse_step_with_rng`, `try_ddim_reverse_step_with_rng`, and `try_ddim_reverse_step`.
3. **Log-Space GRPO and Multiset Smoothed BLEU (`domain_ai::ai::grpo`)**:
   - Add `unbiased_kl_divergence`, `try_clipped_surrogate_objective_log_probs`, and `try_clipped_surrogate_objective` per Shao et al. (2024) DeepSeekMath.
   - Replace horizon-averaged `trajectory_likelihood` in `GrpoController` with exact cumulative `trajectory_log_likelihood` evaluated in log space with zero heap allocations.
   - Replace `HashSet` n-grams in `grpo::metrics` with multiset `HashMap` clipped counts and smoothed `smoothed_bleu`.
4. **Strict LoRAHub Validation, Strategy Dispatch, and Low-Rank Composition (`domain_ai::ai::lorahub`)**:
   - Reject extra keys in `LinearCombinationStrategy::combine` with `LoraError::KeyMismatch`.
   - Invoke `self.combine` inside `LoraEnsemble::optimize_weights_nelder_mead`, and add `LowRankComposition` and `compose_low_rank_adapters` per Huang et al. (2023) LoraHub.

## Consequences

- **Positive**: Eliminates panics, `NaN` noise schedules, zero-weight Transformer outputs, probability ratio underflow, BLEU collapse, and silent LoRA key drops while preserving zero peer `domain_*` dependencies in `domain_ai` and zero-allocation tape/GRPO hot paths.
- **Trade-offs**: Adds new public symbols to `domain_ai` (captured via regenerated `api_baseline` shards) and slightly increases Nelder-Mead per-evaluation allocation when dispatching through arbitrary `CombinationStrategy` implementations.
