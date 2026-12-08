// [cite:cs]
//! Open and closed Jackson queueing network solvers.
//!
//! # Mathematical Definition
//!
//! For an $N$-station open Jackson network with external Poisson arrivals $\boldsymbol{\gamma} \in \mathbb{R}_{\ge 0}^N$,
//! exponential service rates $\boldsymbol{\mu} \in \mathbb{R}_{>0}^N$, and substochastic routing matrix
//! $P \in [0, 1]^{N \times N}$, the steady-state station throughputs satisfy the traffic equations
//! $(I - P^T)\boldsymbol{\lambda} = \boldsymbol{\gamma}$. When $\rho_i = \lambda_i / \mu_i < 1$ for all $i$,
//! Jackson's theorem yields product-form equilibrium with $L_i = \rho_i / (1 - \rho_i)$ and
//! $W_i = 1 / (\mu_i - \lambda_i)$.
//!
//! For a closed single-server Jackson network with population $K$ and visit ratios $\mathbf{v}$,
//! exact Mean Value Analysis (MVA) recurses from $L_i(0) = 0$:
//! $$W_i(k) = \frac{1 + L_i(k - 1)}{\mu_i}, \qquad X(k) = \frac{k}{\sum_{i=1}^N v_i W_i(k)}, \qquad L_i(k) = v_i X(k) W_i(k).$$
//!
//! # Algorithm
//!
//! - Open networks factor $(I - P^T)$ with partial-pivoting LU (`engine_linalg::lu_factor_in_place`
//!   and `lu_solve_factored`) inside a caller-owned `CsScratch` `OwnedByteArena`.
//! - Closed networks optionally derive visit ratios from an irreducible routing matrix via
//!   $(I - P^T)_{1:,1:} \mathbf{v}_{1:} = P^T_{1:,0}$ with $v_0 = 1$, then run iterative MVA
//!   in-place over scratch buffers.
//!
//! # Complexity
//!
//! - Open network solve: $O(N^3)$ time, $O(N^2)$ scratch bytes.
//! - Closed network MVA: $O(K N)$ time, $O(N)$ scratch bytes.
//!
//! # Examples
//!
//! ```rust
//! # use domain_cs::__doctest_facade as oxidizemath;
//! use oxidizemath::cs::systems::OpenJacksonNetwork;
//!
//! // Two-node tandem network: gamma = [2.0, 0.0], mu = [4.0, 5.0], node 0 -> node 1 with prob 1.0.
//! let net = OpenJacksonNetwork::new(
//!     vec![2.0, 0.0],
//!     vec![4.0, 5.0],
//!     vec![0.0, 1.0, 0.0, 0.0],
//! ).expect("valid open Jackson network");
//! let sol = net.solve().expect("stable equilibrium");
//! assert!((sol.throughputs[0] - 2.0).abs() < 1e-12);
//! assert!((sol.throughputs[1] - 2.0).abs() < 1e-12);
//! ```

use crate::cs::CsScratch;
use crate::error::SystemsError;
use engine_linalg::{lu_factor_in_place, lu_solve_factored};
use math_memory::{ArenaLayout, SolverWorkspace};

const ROUTING_TOL: f64 = 1e-12;
const LU_PIVOT_TOL: f64 = 1e-12;

/// Open Jackson queueing network with $N$ single-server M/M/1 stations.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenJacksonNetwork {
    num_stations: usize,
    external_arrivals: Vec<f64>,
    service_rates: Vec<f64>,
    routing: Vec<f64>,
}

/// Steady-state performance metrics of an open Jackson queueing network.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenJacksonSolution {
    /// Effective arrival rates / throughputs $\lambda_i$ at each station.
    pub throughputs: Vec<f64>,
    /// Station utilizations $\rho_i = \lambda_i / \mu_i < 1$.
    pub utilizations: Vec<f64>,
    /// Mean number of customers $L_i = \rho_i / (1 - \rho_i)$ at each station.
    pub mean_queue_lengths: Vec<f64>,
    /// Mean sojourn/response time $W_i = 1 / (\mu_i - \lambda_i)$ at each station.
    pub mean_response_times: Vec<f64>,
    /// Total mean customers $L = \sum_i L_i$ in the network.
    pub total_mean_customers: f64,
    /// Total mean system response time $W = L / \sum_i \gamma_i$ by Little's Law.
    pub total_mean_response_time: f64,
}

/// Closed Jackson queueing network with $N$ single-server FCFS stations.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosedJacksonNetwork {
    num_stations: usize,
    service_rates: Vec<f64>,
    visit_ratios: Vec<f64>,
}

/// Exact MVA steady-state metrics for a closed Jackson network at population $K$.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosedJacksonSolution {
    /// Fixed number of circulating customers $K$.
    pub population: usize,
    /// System throughput $X(K)$.
    pub system_throughput: f64,
    /// Per-station throughputs $X_i(K) = v_i X(K)$.
    pub station_throughputs: Vec<f64>,
    /// Per-station mean queue lengths $L_i(K)$.
    pub mean_queue_lengths: Vec<f64>,
    /// Per-station mean response times $W_i(K)$.
    pub mean_response_times: Vec<f64>,
    /// Per-station utilizations $\rho_i(K) = X_i(K) / \mu_i$.
    pub utilizations: Vec<f64>,
}

#[verified_engine::verified]
fn validate_routing_matrix(n: usize, routing: &[f64]) -> Result<(), SystemsError> {
    if routing.len() != n * n {
        return Err(SystemsError::DimensionMismatch {
            expected: n * n,
            actual: routing.len(),
        });
    }
    for row in routing.chunks_exact(n) {
        let mut row_sum = 0.0;
        for &p in row {
            if !p.is_finite() || p < 0.0 || p > 1.0 + ROUTING_TOL {
                return Err(SystemsError::InvalidParameter {
                    name: "routing_probability",
                    value: p,
                });
            }
            row_sum += p;
        }
        if row_sum > 1.0 + ROUTING_TOL {
            return Err(SystemsError::InvalidParameter {
                name: "routing_row_sum",
                value: row_sum,
            });
        }
        debug_assert!(row_sum >= 0.0);
    }
    Ok(())
}

#[verified_engine::verified]
fn validate_positive_rates(name: &'static str, rates: &[f64]) -> Result<(), SystemsError> {
    for &r in rates {
        if !r.is_finite() || r <= 0.0 {
            return Err(SystemsError::InvalidParameter { name, value: r });
        }
    }
    Ok(())
}

impl OpenJacksonNetwork {
    /// Constructs a validated open Jackson network.
    #[verified_engine::verified]
    pub fn new(
        external_arrivals: Vec<f64>,
        service_rates: Vec<f64>,
        routing: Vec<f64>,
    ) -> Result<Self, SystemsError> {
        let n = service_rates.len();
        if n == 0 {
            return Err(SystemsError::InvalidParameter {
                name: "num_stations",
                value: 0.0,
            });
        }
        if external_arrivals.len() != n {
            return Err(SystemsError::DimensionMismatch {
                expected: n,
                actual: external_arrivals.len(),
            });
        }
        for &g in &external_arrivals {
            if !g.is_finite() || g < 0.0 {
                return Err(SystemsError::InvalidParameter {
                    name: "external_arrival_rate",
                    value: g,
                });
            }
        }
        validate_positive_rates("service_rate", &service_rates)?;
        validate_routing_matrix(n, &routing)?;
        Ok(Self {
            num_stations: n,
            external_arrivals,
            service_rates,
            routing,
        })
    }

    /// Returns the number of stations $N$.
    #[must_use]
    pub const fn num_stations(&self) -> usize {
        self.num_stations
    }

    /// Computes required scratch bytes for [`Self::solve_into`].
    #[must_use]
    pub fn required_scratch_bytes(num_stations: usize) -> usize {
        let mut layout = ArenaLayout::new();
        let _ = layout.reserve::<f64>(num_stations * num_stations);
        let _ = layout.reserve::<usize>(num_stations);
        layout.total_bytes()
    }

    /// Solves the open Jackson network into caller-provided buffers using `scratch` with zero heap allocation.
    ///
    /// Returns `(total_mean_customers, total_mean_response_time)`.
    #[verified_engine::verified]
    pub fn solve_into(
        &self,
        scratch: &mut CsScratch,
        throughputs_out: &mut [f64],
        utilizations_out: &mut [f64],
        queue_lengths_out: &mut [f64],
        response_times_out: &mut [f64],
    ) -> Result<(f64, f64), SystemsError> {
        let n = self.num_stations;
        check_len(n, throughputs_out.len())?;
        check_len(n, utilizations_out.len())?;
        check_len(n, queue_lengths_out.len())?;
        check_len(n, response_times_out.len())?;

        scratch.reset();
        let mut cur = scratch.arena_mut().cursor();
        let a_mat = cur.alloc_slice::<f64>(n * n)?;
        let piv_slice = cur.alloc_slice::<usize>(n)?;
        for (i, a_row) in a_mat.chunks_exact_mut(n).enumerate() {
            for (j, slot) in a_row.iter_mut().enumerate() {
                let diag = if i == j { 1.0 } else { 0.0 };
                let p_ji = self.routing.chunks_exact(n).nth(j).map_or(0.0, |r| r[i]);
                *slot = diag - p_ji;
            }
        }
        debug_assert_eq!(piv_slice.len(), n);
        let _ = lu_factor_in_place(a_mat, n, piv_slice, LU_PIVOT_TOL)?;
        lu_solve_factored(
            a_mat,
            n,
            piv_slice,
            &self.external_arrivals,
            throughputs_out,
        )?;

        compute_open_metrics(
            &self.external_arrivals,
            &self.service_rates,
            throughputs_out,
            utilizations_out,
            queue_lengths_out,
            response_times_out,
        )
    }

    /// Convenience allocating wrapper around [`Self::solve_into`].
    pub fn solve(&self) -> Result<OpenJacksonSolution, SystemsError> {
        let n = self.num_stations;
        let mut scratch = CsScratch::with_capacity(Self::required_scratch_bytes(n));
        let mut throughputs = vec![0.0; n];
        let mut utilizations = vec![0.0; n];
        let mut mean_queue_lengths = vec![0.0; n];
        let mut mean_response_times = vec![0.0; n];
        let (total_mean_customers, total_mean_response_time) = self.solve_into(
            &mut scratch,
            &mut throughputs,
            &mut utilizations,
            &mut mean_queue_lengths,
            &mut mean_response_times,
        )?;
        Ok(OpenJacksonSolution {
            throughputs,
            utilizations,
            mean_queue_lengths,
            mean_response_times,
            total_mean_customers,
            total_mean_response_time,
        })
    }
}

#[verified_engine::verified]
fn check_len(expected: usize, actual: usize) -> Result<(), SystemsError> {
    if actual != expected {
        return Err(SystemsError::DimensionMismatch { expected, actual });
    }
    Ok(())
}

#[verified_engine::verified]
fn compute_open_metrics(
    external_arrivals: &[f64],
    service_rates: &[f64],
    throughputs: &[f64],
    utilizations: &mut [f64],
    queue_lengths: &mut [f64],
    response_times: &mut [f64],
) -> Result<(f64, f64), SystemsError> {
    let mut total_l = 0.0;
    let mut total_gamma = 0.0;
    for i in 0..service_rates.len() {
        let lam = throughputs[i];
        if !lam.is_finite() || lam < -1e-12 {
            return Err(SystemsError::UnstableNetwork {
                node: i,
                utilization: f64::INFINITY,
            });
        }
        let lam_clamped = lam.max(0.0);
        debug_assert!(lam_clamped >= 0.0);
        let rho = lam_clamped / service_rates[i];
        if rho >= 1.0 {
            return Err(SystemsError::UnstableNetwork {
                node: i,
                utilization: rho,
            });
        }
        let l_i = rho / (1.0 - rho);
        let w_i = 1.0 / (service_rates[i] - lam_clamped);
        debug_assert!(l_i.is_finite() && l_i >= 0.0);
        debug_assert!(w_i.is_finite() && w_i > 0.0);
        utilizations[i] = rho;
        queue_lengths[i] = l_i;
        response_times[i] = w_i;
        total_l += l_i;
        total_gamma += external_arrivals[i];
    }
    let total_w = if total_gamma > 0.0 {
        total_l / total_gamma
    } else {
        0.0
    };
    Ok((total_l, total_w))
}

impl ClosedJacksonNetwork {
    /// Constructs a closed Jackson network from explicit positive visit ratios $v_i$.
    #[verified_engine::verified]
    pub fn from_visit_ratios(
        service_rates: Vec<f64>,
        visit_ratios: Vec<f64>,
    ) -> Result<Self, SystemsError> {
        let n = service_rates.len();
        if n == 0 {
            return Err(SystemsError::InvalidParameter {
                name: "num_stations",
                value: 0.0,
            });
        }
        check_len(n, visit_ratios.len())?;
        validate_positive_rates("service_rate", &service_rates)?;
        validate_positive_rates("visit_ratio", &visit_ratios)?;
        Ok(Self {
            num_stations: n,
            service_rates,
            visit_ratios,
        })
    }

    /// Constructs a closed Jackson network from an irreducible stochastic routing matrix $P$,
    /// normalizing $v_0 = 1$ and solving $(I - P^T)_{1:,1:} \mathbf{v}_{1:} = P^T_{1:,0}$.
    pub fn from_routing(service_rates: Vec<f64>, routing: Vec<f64>) -> Result<Self, SystemsError> {
        let n = service_rates.len();
        if n == 0 {
            return Err(SystemsError::InvalidParameter {
                name: "num_stations",
                value: 0.0,
            });
        }
        validate_positive_rates("service_rate", &service_rates)?;
        validate_routing_matrix(n, &routing)?;
        for row in routing.chunks_exact(n) {
            let sum: f64 = row.iter().sum();
            if (sum - 1.0).abs() > 1e-9 {
                return Err(SystemsError::InvalidParameter {
                    name: "stochastic_row_sum",
                    value: sum,
                });
            }
        }
        let mut visit_ratios = vec![1.0; n];
        if n > 1 {
            let m = n - 1;
            let mut a = vec![0.0; m * m];
            let mut rhs = vec![0.0; m];
            for (i, a_row) in a.chunks_exact_mut(m).enumerate() {
                rhs[i] = routing[i + 1];
                for (j, slot) in a_row.iter_mut().enumerate() {
                    let diag = if i == j { 1.0 } else { 0.0 };
                    let p_ji = routing.chunks_exact(n).nth(j + 1).map_or(0.0, |r| r[i + 1]);
                    *slot = diag - p_ji;
                }
            }
            let mut pivots = vec![0_usize; m];
            let _ = lu_factor_in_place(&mut a, m, &mut pivots, LU_PIVOT_TOL)?;
            lu_solve_factored(&a, m, &pivots, &rhs, &mut visit_ratios[1..])?;
        }
        Self::from_visit_ratios(service_rates, visit_ratios)
    }

    /// Returns the station visit ratios.
    #[must_use]
    pub fn visit_ratios(&self) -> &[f64] {
        &self.visit_ratios
    }

    /// Runs exact Mean Value Analysis (MVA) for `population` customers with zero heap allocation.
    ///
    /// Returns the system throughput $X(K)$.
    #[verified_engine::verified]
    pub fn solve_mva_into(
        &self,
        population: usize,
        throughputs_out: &mut [f64],
        queue_lengths_out: &mut [f64],
        response_times_out: &mut [f64],
        utilizations_out: &mut [f64],
    ) -> Result<f64, SystemsError> {
        let n = self.num_stations;
        check_len(n, throughputs_out.len())?;
        check_len(n, queue_lengths_out.len())?;
        check_len(n, response_times_out.len())?;
        check_len(n, utilizations_out.len())?;

        queue_lengths_out.fill(0.0);
        response_times_out.fill(0.0);
        throughputs_out.fill(0.0);
        utilizations_out.fill(0.0);
        if population == 0 {
            return Ok(0.0);
        }

        let mut x_sys = 0.0;
        for k in 1..=population {
            let mut weighted_w = 0.0;
            for i in 0..n {
                let w_i = (1.0 + queue_lengths_out[i]) / self.service_rates[i];
                response_times_out[i] = w_i;
                weighted_w += self.visit_ratios[i] * w_i;
            }
            x_sys = (k as f64) / weighted_w;
            debug_assert!(x_sys.is_finite() && x_sys > 0.0);
            for i in 0..n {
                let x_i = self.visit_ratios[i] * x_sys;
                throughputs_out[i] = x_i;
                queue_lengths_out[i] = x_i * response_times_out[i];
                utilizations_out[i] = x_i / self.service_rates[i];
            }
        }
        debug_assert!(x_sys >= 0.0);
        Ok(x_sys)
    }

    /// Convenience allocating wrapper around [`Self::solve_mva_into`].
    pub fn solve_mva(&self, population: usize) -> Result<ClosedJacksonSolution, SystemsError> {
        let n = self.num_stations;
        let mut station_throughputs = vec![0.0; n];
        let mut mean_queue_lengths = vec![0.0; n];
        let mut mean_response_times = vec![0.0; n];
        let mut utilizations = vec![0.0; n];
        let system_throughput = self.solve_mva_into(
            population,
            &mut station_throughputs,
            &mut mean_queue_lengths,
            &mut mean_response_times,
            &mut utilizations,
        )?;
        Ok(ClosedJacksonSolution {
            population,
            system_throughput,
            station_throughputs,
            mean_queue_lengths,
            mean_response_times,
            utilizations,
        })
    }
}
