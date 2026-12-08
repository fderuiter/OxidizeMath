// [cite:or]
//! Exact 2-machine flow-shop sequencing via Johnson's rule over `OrScratch`.

use super::FlowShopSchedule;
use crate::error::SchedulingError;
use crate::or::OrScratch;

/// Processing times of a single job on a 2-machine flow-shop (`M1 -> M2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowShopJob {
    /// Processing time on machine 1 ($p_{i1} \ge 0$).
    pub machine1: f64,
    /// Processing time on machine 2 ($p_{i2} \ge 0$).
    pub machine2: f64,
}

#[verified_engine::verified]
fn evaluate_flow_shop_makespan(jobs: &[FlowShopJob], order: &[usize]) -> f64 {
    let mut t1: f64 = 0.0;
    let mut t2: f64 = 0.0;
    for &idx in order {
        t1 += jobs[idx].machine1;
        t2 = t2.max(t1) + jobs[idx].machine2;
    }
    t2
}

/// Computes the exact makespan-optimal 2-machine flow-shop sequence via Johnson's rule in `scratch`.
///
/// $$
/// C_{\max}(\pi) = \max_{1 \le k \le n} \left(\sum_{i=1}^{k} p_{\pi(i),1} + \sum_{i=k}^{n} p_{\pi(i),2}\right),
/// \qquad S_1 = \{j : p_{j1} \le p_{j2}\},\ S_2 = \{j : p_{j1} > p_{j2}\}
/// $$
///
/// Reference: Johnson (1954), DOI: `10.1002/nav.3800010110`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Partitions jobs into $S_1$ (ascending $p_{j1}$) followed by $S_2$ (descending $p_{j2}$)
/// in $O(n \log n)$ using `scratch` with zero heap allocations and nonnegative makespan summation.
///
/// # Domain of Validity
/// Requires `jobs.len() >= 1`, `order_out.len() == jobs.len()`, and finite nonnegative processing times.
#[verified_engine::verified]
pub fn solve_johnson_flow_shop_in_place(
    jobs: &[FlowShopJob],
    order_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<f64, SchedulingError> {
    let n = jobs.len();
    if n == 0 || order_out.len() != n {
        return Err(SchedulingError::DimensionMismatch {
            expected: n.max(1),
            actual: order_out.len(),
        });
    }
    for job in jobs {
        if !job.machine1.is_finite() || job.machine1 < 0.0 {
            return Err(SchedulingError::InvalidParameter {
                name: "machine1",
                value: job.machine1,
            });
        }
        if !job.machine2.is_finite() || job.machine2 < 0.0 {
            return Err(SchedulingError::InvalidParameter {
                name: "machine2",
                value: job.machine2,
            });
        }
    }
    let mut cursor = scratch.cursor();
    let set1 = cursor.alloc_slice::<usize>(n)?;
    let set2 = cursor.alloc_slice::<usize>(n)?;
    let mut n1 = 0usize;
    let mut n2 = 0usize;
    for (idx, job) in jobs.iter().enumerate() {
        if job.machine1 <= job.machine2 {
            set1[n1] = idx;
            n1 += 1;
        } else {
            set2[n2] = idx;
            n2 += 1;
        }
    }
    set1[..n1].sort_unstable_by(|&a, &b| {
        jobs[a]
            .machine1
            .total_cmp(&jobs[b].machine1)
            .then_with(|| a.cmp(&b))
    });
    set2[..n2].sort_unstable_by(|&a, &b| {
        jobs[b]
            .machine2
            .total_cmp(&jobs[a].machine2)
            .then_with(|| a.cmp(&b))
    });
    order_out[..n1].copy_from_slice(&set1[..n1]);
    order_out[n1..].copy_from_slice(&set2[..n2]);
    Ok(evaluate_flow_shop_makespan(jobs, order_out))
}

/// Computes the exact makespan-optimal 2-machine flow-shop sequence via Johnson's rule.
///
/// $$
/// C_{\max}^\star = \min_{\pi \in S_n} C_{\max}(\pi)
/// $$
///
/// Reference: Johnson (1954), DOI: `10.1002/nav.3800010110`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates exact partitioning and sorting to [`solve_johnson_flow_shop_in_place`] over `scratch`.
///
/// # Domain of Validity
/// Requires `jobs.len() >= 1` and finite nonnegative processing times.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_johnson_flow_shop(
    jobs: &[FlowShopJob],
    scratch: &mut OrScratch,
) -> Result<FlowShopSchedule, SchedulingError> {
    let mut order = vec![0usize; jobs.len()];
    let makespan = solve_johnson_flow_shop_in_place(jobs, &mut order, scratch)?;
    Ok(FlowShopSchedule { order, makespan })
}
