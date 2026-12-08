//! Overflow-safe Erlang-B loss trunk (`ErlangBTrunk`) and Pollaczek-Khinchine
//! $M/G/1$ queueing model (`Mg1Queue`) extending [`super::queueing`].

use super::{QueueMetrics, QueueingError, validate_rates};

/// Overflow-safe $M/M/c/c$ Erlang-B loss trunk model accepting arbitrary offered load $a > 0$,
/// including overloaded trunks ($a \ge c$).
///
/// ## Mathematical Formulation
/// Evaluates the blocking probability $B(c, a)$ via the numerically stable recurrence
/// $$B(0, a) = 1, \qquad B(k, a) = \frac{a\,B(k - 1, a)}{k + a\,B(k - 1, a)} \quad (k = 1, \dots, c),$$
/// with carried load $a_{\text{carried}} = a\bigl(1 - B(c, a)\bigr)$ and trunk utilization
/// $\rho_{\text{eff}} = a_{\text{carried}} / c$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(c)$ scalar operations.
/// - **Space**: $\mathcal{O}(1)$ stack.
///
/// ## Error Bounds & Conditioning
/// Avoids $a^c / c!$ overflow for arbitrarily large trunk counts $c$ and offered loads $a$;
/// each step satisfies $0 < B(k, a) \le 1$.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::statistics::queueing::ErlangBTrunk;
///
/// let trunk = ErlangBTrunk::new(10.0, 8).unwrap();
/// assert!((trunk.blocking_probability() - 0.338318).abs() < 1e-4);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErlangBTrunk {
    offered_load: f64,
    servers: usize,
}

impl ErlangBTrunk {
    /// Creates an Erlang-B loss trunk with offered load `offered_load` ($a > 0$) and `servers` ($c \ge 1$).
    ///
    /// # Errors
    /// Returns [`QueueingError::InvalidRate`] if `offered_load` is non-positive/non-finite,
    /// or [`QueueingError::InvalidServerCount`] if `servers == 0`.
    #[verified_engine::verified]
    pub fn new(offered_load: f64, servers: usize) -> Result<Self, QueueingError> {
        if !offered_load.is_finite() || offered_load <= 0.0 {
            return Err(QueueingError::InvalidRate {
                name: "offered_load",
                value: offered_load,
            });
        }
        if servers == 0 {
            return Err(QueueingError::InvalidServerCount { servers });
        }
        Ok(Self {
            offered_load,
            servers,
        })
    }

    /// Creates an Erlang-B loss trunk from arrival rate $\lambda > 0$, service rate $\mu > 0$,
    /// and trunk count $c \ge 1$ ($a = \lambda / \mu$).
    ///
    /// # Errors
    /// Returns [`QueueingError`] if rates are invalid or `servers == 0`.
    #[verified_engine::verified]
    pub fn from_rates(
        arrival_rate: f64,
        service_rate: f64,
        servers: usize,
    ) -> Result<Self, QueueingError> {
        validate_rates(arrival_rate, service_rate)?;
        Self::new(arrival_rate / service_rate, servers)
    }

    /// Returns the offered traffic intensity $a = \lambda / \mu$ in Erlangs.
    #[must_use]
    #[verified_engine::verified]
    pub const fn offered_load(&self) -> f64 {
        self.offered_load
    }

    /// Returns the number of parallel trunk circuits $c$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn servers(&self) -> usize {
        self.servers
    }

    /// Evaluates the exact Erlang-B blocking probability $B(c, a) \in (0, 1)$ without overflow.
    #[must_use]
    #[verified_engine::verified]
    pub fn blocking_probability(&self) -> f64 {
        let a = self.offered_load;
        let mut b = 1.0_f64;
        for k in 1..=self.servers {
            let ab = a * b;
            b = ab / (k as f64 + ab);
        }
        b
    }

    /// Returns the carried traffic load $a (1 - B(c, a))$ in Erlangs.
    #[must_use]
    #[verified_engine::verified]
    pub fn carried_load(&self) -> f64 {
        self.offered_load * (1.0 - self.blocking_probability())
    }

    /// Returns the blocked traffic load $a B(c, a)$ in Erlangs.
    #[must_use]
    #[verified_engine::verified]
    pub fn blocked_load(&self) -> f64 {
        self.offered_load * self.blocking_probability()
    }

    /// Returns the effective per-trunk utilization $a(1 - B(c, a)) / c \in (0, 1)$.
    #[must_use]
    #[verified_engine::verified]
    pub fn utilization(&self) -> f64 {
        self.carried_load() / self.servers as f64
    }
}

/// Stationary $M/G/1$ single-server queue with Poisson arrivals and general service-time
/// mean $E(S)$ and variance $\operatorname{Var}(S)$ solved via the Pollaczek-Khinchine formula.
///
/// ## Mathematical Formulation
/// For $\lambda > 0$, $E(S) > 0$, $\operatorname{Var}(S) \ge 0$, $C_s^2 = \operatorname{Var}(S) / E(S)^2$,
/// and $\rho = \lambda E(S) < 1$:
/// $$W_q = \frac{\rho\,E(S)\,(1 + C_s^2)}{2(1 - \rho)}, \quad L_q = \lambda W_q, \quad
/// W = W_q + E(S), \quad L = \lambda W.$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(1)$ closed-form evaluation.
/// - **Space**: $\mathcal{O}(1)$ stack.
///
/// ## Error Bounds & Conditioning
/// Exact closed-form moments; reduces identically to $M/M/1$ at $C_s^2 = 1$ and $M/D/1$ at $C_s^2 = 0$.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::statistics::queueing::Mg1Queue;
///
/// let q = Mg1Queue::from_scv(0.8, 1.0, 5.0).unwrap();
/// assert!((q.metrics().mean_waiting_time - 12.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mg1Queue {
    arrival_rate: f64,
    mean_service_time: f64,
    service_variance: f64,
}

impl Mg1Queue {
    /// Creates a stable $M/G/1$ queue from arrival rate $\lambda > 0$, mean service time $E(S) > 0$,
    /// and service-time variance $\operatorname{Var}(S) \ge 0$ with $\rho = \lambda E(S) < 1$.
    ///
    /// # Errors
    /// Returns [`QueueingError::InvalidRate`] for invalid parameters or [`QueueingError::UnstableQueue`]
    /// if $\lambda E(S) \ge 1$.
    #[verified_engine::verified]
    pub fn new(
        arrival_rate: f64,
        mean_service_time: f64,
        service_variance: f64,
    ) -> Result<Self, QueueingError> {
        if !arrival_rate.is_finite() || arrival_rate <= 0.0 {
            return Err(QueueingError::InvalidRate {
                name: "arrival_rate",
                value: arrival_rate,
            });
        }
        if !mean_service_time.is_finite() || mean_service_time <= 0.0 {
            return Err(QueueingError::InvalidRate {
                name: "mean_service_time",
                value: mean_service_time,
            });
        }
        if !service_variance.is_finite() || service_variance < 0.0 {
            return Err(QueueingError::InvalidRate {
                name: "service_variance",
                value: service_variance,
            });
        }
        let rho = arrival_rate * mean_service_time;
        if rho >= 1.0 {
            return Err(QueueingError::UnstableQueue { utilization: rho });
        }
        Ok(Self {
            arrival_rate,
            mean_service_time,
            service_variance,
        })
    }

    /// Creates a stable $M/G/1$ queue from $\lambda$, $E(S)$, and squared coefficient of variation $C_s^2 \ge 0$.
    ///
    /// # Errors
    /// Returns [`QueueingError`] on invalid parameters or $\rho \ge 1$.
    #[verified_engine::verified]
    pub fn from_scv(
        arrival_rate: f64,
        mean_service_time: f64,
        scv: f64,
    ) -> Result<Self, QueueingError> {
        if !scv.is_finite() || scv < 0.0 {
            return Err(QueueingError::InvalidRate {
                name: "scv",
                value: scv,
            });
        }
        let variance = scv * mean_service_time * mean_service_time;
        Self::new(arrival_rate, mean_service_time, variance)
    }

    /// Returns arrival rate $\lambda$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn arrival_rate(&self) -> f64 {
        self.arrival_rate
    }

    /// Returns mean service time $E(S)$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn mean_service_time(&self) -> f64 {
        self.mean_service_time
    }

    /// Returns service-time variance $\operatorname{Var}(S)$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn service_variance(&self) -> f64 {
        self.service_variance
    }

    /// Returns squared coefficient of variation $C_s^2 = \operatorname{Var}(S) / E(S)^2$.
    #[must_use]
    #[verified_engine::verified]
    pub fn squared_cv(&self) -> f64 {
        self.service_variance / (self.mean_service_time * self.mean_service_time)
    }

    /// Returns server utilization $\rho = \lambda E(S)$.
    #[must_use]
    #[verified_engine::verified]
    pub fn utilization(&self) -> f64 {
        self.arrival_rate * self.mean_service_time
    }

    /// Evaluates exact Pollaczek-Khinchine steady-state queue metrics.
    #[must_use]
    #[verified_engine::verified]
    pub fn metrics(&self) -> QueueMetrics {
        let rho = self.utilization();
        let e_s2 = self.service_variance + self.mean_service_time * self.mean_service_time;
        let w_q = (self.arrival_rate * e_s2) / (2.0 * (1.0 - rho));
        let l_q = self.arrival_rate * w_q;
        let w = w_q + self.mean_service_time;
        let l = self.arrival_rate * w;
        QueueMetrics {
            utilization: rho,
            idle_probability: 1.0 - rho,
            prob_wait: rho,
            mean_in_system: l,
            mean_in_queue: l_q,
            mean_sojourn_time: w,
            mean_waiting_time: w_q,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pure_math::statistics::queueing::Mm1Queue;
    use approx::assert_relative_eq;

    #[test]
    fn test_erlang_b_overload_and_recurrence() {
        // Overloaded trunk: a = 10, c = 8 => B(8, 10) ≈ 0.33831843
        let trunk = ErlangBTrunk::new(10.0, 8).unwrap();
        let b = trunk.blocking_probability();
        assert_relative_eq!(b, 0.3383184328873665, epsilon = 1e-12);
        assert!(trunk.utilization() < 1.0);
        assert_relative_eq!(
            trunk.carried_load() + trunk.blocked_load(),
            10.0,
            epsilon = 1e-12
        );
        // Large trunk count should never overflow
        let huge = ErlangBTrunk::new(500.0, 500).unwrap();
        assert!(huge.blocking_probability().is_finite());
        assert!(huge.blocking_probability() > 0.0 && huge.blocking_probability() < 0.1);
    }

    #[test]
    fn test_mg1_pollaczek_khinchine_matches_mm1_md1_and_high_variance() {
        // High-variance Cs^2 = 5 at rho = 0.8 => W_q = 12.0 vs M/M/1 W_q = 4.0 (3.0x)
        let mg1_hv = Mg1Queue::from_scv(0.8, 1.0, 5.0).unwrap();
        let mm1 = Mm1Queue::new(0.8, 1.0).unwrap();
        assert_relative_eq!(mm1.metrics().mean_waiting_time, 4.0, epsilon = 1e-12);
        assert_relative_eq!(mg1_hv.metrics().mean_waiting_time, 12.0, epsilon = 1e-12);

        // Exponential service (Cs^2 = 1) matches M/M/1
        let mg1_exp = Mg1Queue::from_scv(0.8, 1.0, 1.0).unwrap();
        assert_relative_eq!(
            mg1_exp.metrics().mean_waiting_time,
            mm1.metrics().mean_waiting_time,
            epsilon = 1e-12
        );

        // Deterministic service M/D/1 (Cs^2 = 0) has half the M/M/1 waiting time
        let md1 = Mg1Queue::from_scv(0.8, 1.0, 0.0).unwrap();
        assert_relative_eq!(md1.metrics().mean_waiting_time, 2.0, epsilon = 1e-12);
    }
}

// [cite:clinical_trials_statistics]
