// [cite:or]
//! Serial Schedule Generation Scheme (SSGS) for the Resource-Constrained Project Scheduling Problem (RCPSP).

use super::RcpspSchedule;
use crate::error::SchedulingError;
use crate::or::OrScratch;
use math_commons::math_kernel::types::flatten_2d_index;

#[verified_engine::verified]
fn validate_rcpsp_inputs(
    durations: &[usize],
    precedences: &[(usize, usize)],
    resource_demands: &[usize],
    resource_capacities: &[usize],
    starts_out: &[usize],
) -> Result<(), SchedulingError> {
    let n = durations.len();
    let r = resource_capacities.len();
    if n == 0 || starts_out.len() != n {
        return Err(SchedulingError::DimensionMismatch {
            expected: n.max(1),
            actual: starts_out.len(),
        });
    }
    let expected_dem = n.checked_mul(r).ok_or(SchedulingError::DimensionMismatch {
        expected: usize::MAX,
        actual: resource_demands.len(),
    })?;
    if resource_demands.len() != expected_dem {
        return Err(SchedulingError::DimensionMismatch {
            expected: expected_dem,
            actual: resource_demands.len(),
        });
    }
    for &(u, v) in precedences {
        if u >= n {
            return Err(SchedulingError::IndexOutOfBounds { index: u, limit: n });
        }
        if v >= n {
            return Err(SchedulingError::IndexOutOfBounds { index: v, limit: n });
        }
    }
    for i in 0..n {
        for k in 0..r {
            if resource_demands[flatten_2d_index(k, i, r)] > resource_capacities[k] {
                return Err(SchedulingError::Infeasible {
                    reason: "activity resource demand exceeds renewable capacity",
                });
            }
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn build_rcpsp_topo_order(
    n: usize,
    precedences: &[(usize, usize)],
    head_offsets: &mut [usize],
    write_cursor: &mut [usize],
    csr_to: &mut [usize],
    in_degree: &mut [usize],
    topo: &mut [usize],
) -> Result<(), SchedulingError> {
    head_offsets.fill(0);
    in_degree.fill(0);
    for &(u, v) in precedences {
        head_offsets[u + 1] += 1;
        in_degree[v] += 1;
    }
    for u in 0..n {
        head_offsets[u + 1] += head_offsets[u];
    }
    write_cursor[..n].copy_from_slice(&head_offsets[..n]);
    for &(u, v) in precedences {
        let p = write_cursor[u];
        csr_to[p] = v;
        write_cursor[u] = p + 1;
    }
    let mut head = 0usize;
    let mut tail = 0usize;
    for (u, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            topo[tail] = u;
            tail += 1;
        }
    }
    while head < tail {
        let u = topo[head];
        head += 1;
        for &v in &csr_to[head_offsets[u]..head_offsets[u + 1]] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                topo[tail] = v;
                tail += 1;
            }
        }
    }
    if tail != n {
        return Err(SchedulingError::CyclicPrecedence);
    }
    Ok(())
}

#[verified_engine::verified]
fn earliest_resource_feasible_time(
    earliest: usize,
    duration: usize,
    horizon: usize,
    num_res: usize,
    demands: &[usize],
    capacities: &[usize],
    usage: &[usize],
) -> usize {
    if duration == 0 || num_res == 0 {
        return earliest;
    }
    let mut t = earliest;
    while t.checked_add(duration).is_some_and(|end| end <= horizon) {
        let mut ok = true;
        for dt in 0..duration {
            let row = (t + dt) * num_res;
            for k in 0..num_res {
                if usage[row + k] > capacities[k] - demands[k] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return t;
        }
        t += 1;
    }
    t
}

#[verified_engine::verified]
fn record_rcpsp_usage(
    start: usize,
    finish: usize,
    num_res: usize,
    demands: &[usize],
    usage: &mut [usize],
) -> Result<(), SchedulingError> {
    for t in start..finish {
        let row = t * num_res;
        for k in 0..num_res {
            usage[row + k] = usage[row + k].checked_add(demands[k]).ok_or(
                SchedulingError::DimensionMismatch {
                    expected: usize::MAX,
                    actual: usage[row + k],
                },
            )?;
        }
    }
    Ok(())
}

/// Computes a feasible RCPSP schedule via the Serial Schedule Generation Scheme (SSGS) in `scratch`.
///
/// $$
/// S_v \ge S_u + d_u \;\;\forall (u,v) \in E, \qquad
/// \sum_{i : S_i \le t < S_i + d_i} r_{ik} \le R_k \;\;\forall t, k
/// $$
///
/// Reference: Kolisch (1996), DOI: `10.1016/0377-2217(95)00357-6`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Schedules activities in topological order at the earliest precedence- and resource-feasible
/// integer time bucket inside `scratch`, guaranteeing zero heap allocations and exact feasibility.
///
/// # Domain of Validity
/// Requires `durations.len() >= 1`, acyclic `precedences`, `resource_demands.len() == n * num_resources`,
/// per-activity demands `<= resource_capacities`, and `starts_out.len() == durations.len()`.
#[verified_engine::verified]
pub fn solve_rcpsp_serial_in_place(
    durations: &[usize],
    precedences: &[(usize, usize)],
    resource_demands: &[usize],
    resource_capacities: &[usize],
    starts_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<usize, SchedulingError> {
    validate_rcpsp_inputs(
        durations,
        precedences,
        resource_demands,
        resource_capacities,
        starts_out,
    )?;
    let n = durations.len();
    let r = resource_capacities.len();
    let horizon = durations
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
        .ok_or(SchedulingError::DimensionMismatch {
            expected: usize::MAX,
            actual: n,
        })?
        .max(1);
    let usage_len = horizon
        .checked_mul(r)
        .ok_or(SchedulingError::DimensionMismatch {
            expected: usize::MAX,
            actual: horizon,
        })?;
    let mut cursor = scratch.cursor();
    let head_offsets = cursor.alloc_slice::<usize>(n + 1)?;
    let write_cursor = cursor.alloc_slice::<usize>(n)?;
    let csr_to = cursor.alloc_slice::<usize>(precedences.len())?;
    let in_degree = cursor.alloc_slice::<usize>(n)?;
    let topo = cursor.alloc_slice::<usize>(n)?;
    let earliest_pred = cursor.alloc_slice::<usize>(n)?;
    let usage = cursor.alloc_slice::<usize>(usage_len)?;

    build_rcpsp_topo_order(
        n,
        precedences,
        head_offsets,
        write_cursor,
        csr_to,
        in_degree,
        topo,
    )?;
    starts_out.fill(0);
    let mut makespan = 0usize;
    for &u in topo.iter() {
        let dur = durations[u];
        let dem = &resource_demands[u * r..(u + 1) * r];
        let start = earliest_resource_feasible_time(
            earliest_pred[u],
            dur,
            horizon,
            r,
            dem,
            resource_capacities,
            usage,
        );
        starts_out[u] = start;
        let finish = start
            .checked_add(dur)
            .ok_or(SchedulingError::DimensionMismatch {
                expected: usize::MAX,
                actual: start,
            })?;
        if finish > makespan {
            makespan = finish;
        }
        record_rcpsp_usage(start, finish, r, dem, usage)?;
        for &v in &csr_to[head_offsets[u]..head_offsets[u + 1]] {
            if finish > earliest_pred[v] {
                earliest_pred[v] = finish;
            }
        }
    }
    Ok(makespan)
}

/// Computes a feasible RCPSP schedule via the Serial Schedule Generation Scheme using `scratch`.
///
/// $$
/// \min C_{\max} = \max_{i} (S_i + d_i)
/// $$
///
/// Reference: Kolisch (1996), DOI: `10.1016/0377-2217(95)00357-6`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates topological ordering and resource-profile scheduling to [`solve_rcpsp_serial_in_place`].
///
/// # Domain of Validity
/// Requires `durations.len() >= 1`, acyclic `precedences`, and feasible renewable resource demands.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_rcpsp_serial(
    durations: &[usize],
    precedences: &[(usize, usize)],
    resource_demands: &[usize],
    resource_capacities: &[usize],
    scratch: &mut OrScratch,
) -> Result<RcpspSchedule, SchedulingError> {
    let mut start_times = vec![0usize; durations.len()];
    let makespan = solve_rcpsp_serial_in_place(
        durations,
        precedences,
        resource_demands,
        resource_capacities,
        &mut start_times,
        scratch,
    )?;
    Ok(RcpspSchedule {
        start_times,
        makespan,
    })
}
