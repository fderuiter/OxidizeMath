// [cite:or]
//! Disjunctive graph Job-Shop Scheduling (`J || C_max`) via MWKR dispatch and critical-swap search.

use super::JobShopSchedule;
use crate::error::SchedulingError;
use crate::or::OrScratch;
use crate::or::numerics::rel_tol;
use math_commons::math_kernel::types::flatten_2d_index;

/// Single operation inside a job's machine routing sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JobShopOperation {
    /// Target machine index `0..num_machines`.
    pub machine: usize,
    /// Nonnegative processing duration.
    pub duration: f64,
}

#[verified_engine::verified]
fn validate_job_shop_inputs(
    num_jobs: usize,
    num_machines: usize,
    ops: &[JobShopOperation],
    starts_out: &[f64],
) -> Result<(), SchedulingError> {
    if num_jobs == 0 || num_machines == 0 {
        return Err(SchedulingError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let total_ops =
        num_jobs
            .checked_mul(num_machines)
            .ok_or(SchedulingError::DimensionMismatch {
                expected: usize::MAX,
                actual: ops.len(),
            })?;
    if ops.len() != total_ops || starts_out.len() != total_ops {
        return Err(SchedulingError::DimensionMismatch {
            expected: total_ops,
            actual: ops.len().min(starts_out.len()),
        });
    }
    let mut total_duration = 0.0f64;
    for op in ops {
        if op.machine >= num_machines {
            return Err(SchedulingError::IndexOutOfBounds {
                index: op.machine,
                limit: num_machines,
            });
        }
        if !op.duration.is_finite() || op.duration < 0.0 {
            return Err(SchedulingError::InvalidParameter {
                name: "duration",
                value: op.duration,
            });
        }
        total_duration += op.duration;
        if !total_duration.is_finite() {
            return Err(SchedulingError::InvalidParameter {
                name: "duration",
                value: total_duration,
            });
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn validate_machine_counts(
    num_jobs: usize,
    ops: &[JobShopOperation],
    mach_counts: &mut [usize],
) -> Result<(), SchedulingError> {
    mach_counts.fill(0);
    for op in ops {
        mach_counts[op.machine] += 1;
    }
    if mach_counts.iter().any(|&count| count != num_jobs) {
        return Err(SchedulingError::Infeasible {
            reason: "each machine must appear exactly num_jobs times",
        });
    }
    Ok(())
}

struct DisjunctiveEvalBuf<'a> {
    in_deg: &'a mut [usize],
    mach_next: &'a mut [usize],
    queue: &'a mut [usize],
}

struct MwkrBuf<'a> {
    job_step: &'a mut [usize],
    job_ready: &'a mut [f64],
    job_rem_work: &'a mut [f64],
    mach_ready: &'a mut [f64],
    mach_len: &'a mut [usize],
}

#[verified_engine::verified]
fn evaluate_disjunctive_graph(
    num_jobs: usize,
    num_machines: usize,
    ops: &[JobShopOperation],
    mach_seq: &[usize],
    buf: &mut DisjunctiveEvalBuf<'_>,
    starts: &mut [f64],
) -> Option<f64> {
    let total = num_jobs * num_machines;
    buf.in_deg.fill(0);
    buf.mach_next.fill(usize::MAX);
    starts.fill(0.0);
    for j in 0..num_jobs {
        for k in 1..num_machines {
            buf.in_deg[flatten_2d_index(k, j, num_machines)] += 1;
        }
    }
    for m in 0..num_machines {
        let base = m * num_jobs;
        for pos in 0..(num_jobs - 1) {
            let u = mach_seq[base + pos];
            let v = mach_seq[base + pos + 1];
            buf.mach_next[u] = v;
            buf.in_deg[v] += 1;
        }
    }
    let mut head = 0usize;
    let mut tail = 0usize;
    for (op_id, &deg) in buf.in_deg.iter().enumerate() {
        if deg == 0 {
            buf.queue[tail] = op_id;
            tail += 1;
        }
    }
    let mut makespan = 0.0f64;
    while head < tail {
        let u = buf.queue[head];
        head += 1;
        let finish = starts[u] + ops[u].duration;
        if finish > makespan {
            makespan = finish;
        }
        let step_in_job = u % num_machines;
        if step_in_job + 1 < num_machines {
            let v = u + 1;
            if finish > starts[v] {
                starts[v] = finish;
            }
            buf.in_deg[v] -= 1;
            if buf.in_deg[v] == 0 {
                buf.queue[tail] = v;
                tail += 1;
            }
        }
        let mv = buf.mach_next[u];
        if mv != usize::MAX {
            if finish > starts[mv] {
                starts[mv] = finish;
            }
            buf.in_deg[mv] -= 1;
            if buf.in_deg[mv] == 0 {
                buf.queue[tail] = mv;
                tail += 1;
            }
        }
    }
    (tail == total).then_some(makespan)
}

#[verified_engine::verified]
fn build_mwkr_initial_sequences(
    num_jobs: usize,
    num_machines: usize,
    ops: &[JobShopOperation],
    buf: &mut MwkrBuf<'_>,
    mach_seq: &mut [usize],
) {
    buf.job_step.fill(0);
    buf.job_ready.fill(0.0);
    buf.mach_ready.fill(0.0);
    buf.mach_len.fill(0);
    for j in 0..num_jobs {
        let mut sum = 0.0;
        for k in 0..num_machines {
            sum += ops[flatten_2d_index(k, j, num_machines)].duration;
        }
        buf.job_rem_work[j] = sum;
    }
    let total = num_jobs * num_machines;
    for _ in 0..total {
        let mut best_j: Option<usize> = None;
        let mut best_est = f64::INFINITY;
        let mut best_rem = -1.0f64;
        for j in 0..num_jobs {
            if buf.job_step[j] >= num_machines {
                continue;
            }
            let op = ops[j * num_machines + buf.job_step[j]];
            let est = buf.job_ready[j].max(buf.mach_ready[op.machine]);
            let better = match best_j {
                None => true,
                Some(_) => {
                    let tol = rel_tol(est.max(best_est));
                    best_est - est > tol
                        || ((est - best_est).abs() <= tol && buf.job_rem_work[j] > best_rem)
                }
            };
            if better {
                best_est = est;
                best_rem = buf.job_rem_work[j];
                best_j = Some(j);
            }
        }
        let Some(best_j) = best_j else {
            break;
        };
        let op_id = best_j * num_machines + buf.job_step[best_j];
        let op = ops[op_id];
        let end = best_est + op.duration;
        let m = op.machine;
        mach_seq[m * num_jobs + buf.mach_len[m]] = op_id;
        buf.mach_len[m] += 1;
        buf.mach_ready[m] = end;
        buf.job_ready[best_j] = end;
        buf.job_rem_work[best_j] -= op.duration;
        buf.job_step[best_j] += 1;
    }
}

/// Solves Job-Shop Scheduling (`J || C_max`) via MWKR dispatch and disjunctive adjacent-swap search.
///
/// $$
/// \min C_{\max} \quad \text{s.t.} \quad S_{j,k+1} \ge S_{j,k} + p_{j,k},\;
/// (S_{i} \ge S_{l} + p_{l} \;\lor\; S_{l} \ge S_{i} + p_{i}) \;\forall m(i)=m(l)
/// $$
///
/// Reference: Van Laarhoven, Aarts & Lenstra (1992), DOI: `10.1287/opre.40.1.113`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Verifies acyclicity of every candidate disjunctive swap via topological longest-path evaluation
/// inside `scratch`, preserving feasibility and monotonic makespan descent with zero heap allocations.
///
/// # Domain of Validity
/// Requires `num_jobs >= 1`, `num_machines >= 1`, `ops.len() == starts_out.len() == num_jobs * num_machines`,
/// valid machine indices `< num_machines`, and finite nonnegative durations.
#[verified_engine::verified]
pub fn solve_job_shop_in_place(
    num_jobs: usize,
    num_machines: usize,
    ops: &[JobShopOperation],
    starts_out: &mut [f64],
    scratch: &mut OrScratch,
) -> Result<f64, SchedulingError> {
    validate_job_shop_inputs(num_jobs, num_machines, ops, starts_out)?;
    let total = num_jobs * num_machines;
    let mut cursor = scratch.cursor();
    let mut mwkr = MwkrBuf {
        job_step: cursor.alloc_slice::<usize>(num_jobs)?,
        job_ready: cursor.alloc_slice::<f64>(num_jobs)?,
        job_rem_work: cursor.alloc_slice::<f64>(num_jobs)?,
        mach_ready: cursor.alloc_slice::<f64>(num_machines)?,
        mach_len: cursor.alloc_slice::<usize>(num_machines)?,
    };
    let mach_seq = cursor.alloc_slice::<usize>(total)?;
    let mut eval = DisjunctiveEvalBuf {
        in_deg: cursor.alloc_slice::<usize>(total)?,
        mach_next: cursor.alloc_slice::<usize>(total)?,
        queue: cursor.alloc_slice::<usize>(total)?,
    };
    let trial_starts = cursor.alloc_slice::<f64>(total)?;

    validate_machine_counts(num_jobs, ops, mwkr.mach_len)?;
    build_mwkr_initial_sequences(num_jobs, num_machines, ops, &mut mwkr, mach_seq);
    let mut best_cmax =
        evaluate_disjunctive_graph(num_jobs, num_machines, ops, mach_seq, &mut eval, starts_out)
            .ok_or(SchedulingError::CyclicPrecedence)?;

    for _ in 0..32 {
        let mut improved = false;
        for m in 0..num_machines {
            let base = m * num_jobs;
            for pos in 0..(num_jobs.saturating_sub(1)) {
                mach_seq.swap(base + pos, base + pos + 1);
                if let Some(cmax) = evaluate_disjunctive_graph(
                    num_jobs,
                    num_machines,
                    ops,
                    mach_seq,
                    &mut eval,
                    trial_starts,
                ) && best_cmax - cmax > rel_tol(best_cmax)
                {
                    best_cmax = cmax;
                    starts_out.copy_from_slice(trial_starts);
                    improved = true;
                } else {
                    mach_seq.swap(base + pos, base + pos + 1);
                }
            }
        }
        if !improved {
            break;
        }
    }
    Ok(best_cmax)
}

/// Solves Job-Shop Scheduling (`J || C_max`) via MWKR dispatch and disjunctive local search using `scratch`.
///
/// $$
/// \min C_{\max} = \max_{j,k} (S_{j,k} + p_{j,k})
/// $$
///
/// Reference: Van Laarhoven, Aarts & Lenstra (1992), DOI: `10.1287/opre.40.1.113`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates disjunctive evaluation and local search to [`solve_job_shop_in_place`].
///
/// # Domain of Validity
/// Requires `num_jobs >= 1`, `num_machines >= 1`, and `ops.len() == num_jobs * num_machines`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_job_shop(
    num_jobs: usize,
    num_machines: usize,
    ops: &[JobShopOperation],
    scratch: &mut OrScratch,
) -> Result<JobShopSchedule, SchedulingError> {
    let mut start_times = vec![0.0; ops.len()];
    let makespan = solve_job_shop_in_place(num_jobs, num_machines, ops, &mut start_times, scratch)?;
    Ok(JobShopSchedule {
        start_times,
        makespan,
    })
}
