// [cite:or]
//! Topological Critical Path Method (CPM) project scheduling over `OrScratch`.

use super::CpmSchedule;
use crate::error::SchedulingError;
use crate::or::OrScratch;

#[verified_engine::verified]
fn validate_cpm_inputs(
    durations: &[f64],
    precedences: &[(usize, usize)],
    es_out: &[f64],
    ls_out: &[f64],
) -> Result<(), SchedulingError> {
    let n = durations.len();
    if n == 0 || es_out.len() != n || ls_out.len() != n {
        return Err(SchedulingError::DimensionMismatch {
            expected: n.max(1),
            actual: es_out.len().min(ls_out.len()),
        });
    }
    for &d in durations {
        if !d.is_finite() || d < 0.0 {
            return Err(SchedulingError::InvalidParameter {
                name: "durations",
                value: d,
            });
        }
    }
    for &(u, v) in precedences {
        if u >= n {
            return Err(SchedulingError::IndexOutOfBounds { index: u, limit: n });
        }
        if v >= n {
            return Err(SchedulingError::IndexOutOfBounds { index: v, limit: n });
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn kahn_topological_sort(
    n: usize,
    precedences: &[(usize, usize)],
    head_offsets: &mut [usize],
    write_cursor: &mut [usize],
    csr_to: &mut [usize],
    in_degree: &mut [usize],
    topo_out: &mut [usize],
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
            topo_out[tail] = u;
            tail += 1;
        }
    }
    while head < tail {
        let u = topo_out[head];
        head += 1;
        for &v in &csr_to[head_offsets[u]..head_offsets[u + 1]] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                topo_out[tail] = v;
                tail += 1;
            }
        }
    }
    if tail != n {
        return Err(SchedulingError::CyclicPrecedence);
    }
    Ok(())
}

/// Computes earliest/latest start times and project makespan via topological CPM in `scratch`.
///
/// $$
/// ES_v = \max_{(u,v) \in E} (ES_u + d_u), \qquad LF_u = \min_{(u,v) \in E} (LF_v - d_v), \qquad S_u = LS_u - ES_u
/// $$
///
/// Reference: Kelley & Walker (1959), DOI: `10.1145/1460299.1460318`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Runs $O(V + E)$ CSR Kahn topological sorting with exact cycle detection and forward/backward
/// critical-path passes inside `scratch` with zero heap allocations.
///
/// # Domain of Validity
/// Requires `durations.len() >= 1`, finite nonnegative durations, acyclic `precedences` with
/// indices `< durations.len()`, and `es_out.len() == ls_out.len() == durations.len()`.
#[verified_engine::verified]
pub fn solve_cpm_in_place(
    durations: &[f64],
    precedences: &[(usize, usize)],
    es_out: &mut [f64],
    ls_out: &mut [f64],
    scratch: &mut OrScratch,
) -> Result<f64, SchedulingError> {
    validate_cpm_inputs(durations, precedences, es_out, ls_out)?;
    let n = durations.len();
    let m = precedences.len();
    let mut cursor = scratch.cursor();
    let head_offsets = cursor.alloc_slice::<usize>(n + 1)?;
    let write_cursor = cursor.alloc_slice::<usize>(n)?;
    let csr_to = cursor.alloc_slice::<usize>(m)?;
    let in_degree = cursor.alloc_slice::<usize>(n)?;
    let topo = cursor.alloc_slice::<usize>(n)?;

    kahn_topological_sort(
        n,
        precedences,
        head_offsets,
        write_cursor,
        csr_to,
        in_degree,
        topo,
    )?;

    es_out.fill(0.0);
    let mut makespan = 0.0f64;
    for &u in topo.iter() {
        let ef = es_out[u] + durations[u];
        if ef > makespan {
            makespan = ef;
        }
        for &v in &csr_to[head_offsets[u]..head_offsets[u + 1]] {
            if ef > es_out[v] {
                es_out[v] = ef;
            }
        }
    }
    for &u in topo.iter().rev() {
        let mut lf = makespan;
        for &v in &csr_to[head_offsets[u]..head_offsets[u + 1]] {
            if ls_out[v] < lf {
                lf = ls_out[v];
            }
        }
        ls_out[u] = lf - durations[u];
    }
    Ok(makespan)
}

/// Computes the full Critical Path Method schedule (ES, EF, LS, LF, slack, critical mask) using `scratch`.
///
/// $$
/// C_{\max} = \max_{v \in V} (ES_v + d_v)
/// $$
///
/// Reference: Kelley & Walker (1959), DOI: `10.1145/1460299.1460318`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates topological ordering and forward/backward passes to [`solve_cpm_in_place`].
///
/// # Domain of Validity
/// Requires `durations.len() >= 1`, finite nonnegative durations, and acyclic `precedences`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_cpm(
    durations: &[f64],
    precedences: &[(usize, usize)],
    scratch: &mut OrScratch,
) -> Result<CpmSchedule, SchedulingError> {
    let n = durations.len();
    let mut es = vec![0.0; n];
    let mut ls = vec![0.0; n];
    let makespan = solve_cpm_in_place(durations, precedences, &mut es, &mut ls, scratch)?;
    let mut ef = Vec::with_capacity(n);
    let mut lf = Vec::with_capacity(n);
    let mut slack = Vec::with_capacity(n);
    let mut is_critical = Vec::with_capacity(n);
    for i in 0..n {
        ef.push(es[i] + durations[i]);
        lf.push(ls[i] + durations[i]);
        let s = (ls[i] - es[i]).max(0.0);
        slack.push(s);
        is_critical.push(s <= 1e-12);
    }
    Ok(CpmSchedule {
        earliest_start: es,
        earliest_finish: ef,
        latest_start: ls,
        latest_finish: lf,
        total_slack: slack,
        is_critical,
        makespan,
    })
}
