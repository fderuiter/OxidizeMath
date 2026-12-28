//! EM and Fisher-scoring / Newton-Raphson MLE estimators for covariate ZIP regression.

use super::core::Count;
use super::link_functions::{LogLink, LogitLink};
use super::regression::ZipRegression;
use crate::error::ZipError;
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Result of fitting a covariate Zero-Inflated Poisson (ZIP) regression model.
#[derive(Debug, Clone)]
pub struct ZipFitResult {
    /// Estimated count-model coefficients $\hat{\beta}$ ($\log \lambda = X\beta$).
    pub beta: DVector<f64>,
    /// Estimated zero-inflation coefficients $\hat{\alpha}$ ($\operatorname{logit}\rho = Z\alpha$).
    pub alpha: DVector<f64>,
    /// Maximized log-likelihood $\ell(\hat{\beta}, \hat{\alpha})$.
    pub log_likelihood: f64,
    /// Asymptotic covariance matrix $I_{\mathrm{obs}}^{-1}$ ordered as $[\beta; \alpha]$.
    pub covariance: DMatrix<f64>,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether the convergence criterion was satisfied.
    pub converged: bool,
}

#[verified_engine::verified]
fn clamp_linpred(val: f64) -> f64 {
    val.clamp(-20.0, 20.0)
}

fn posterior_zero_weights(
    counts: &[Count],
    x: &DMatrix<f64>,
    z: &DMatrix<f64>,
    beta: &DVector<f64>,
    alpha: &DVector<f64>,
    w_out: &mut [f64],
) {
    let n = counts.len();
    for i in 0..n {
        if counts[i].value() == 0 {
            let eta = clamp_linpred(x.row_dot(i, beta));
            let gamma = clamp_linpred(z.row_dot(i, alpha));
            let lambda = LogLink::link(eta);
            let rho = LogitLink::link(gamma);
            let p0 = rho + (1.0 - rho) * (-lambda).exp();
            w_out[i] = if p0 > 1e-300 {
                (rho / p0).clamp(0.0, 1.0)
            } else {
                rho
            };
        } else {
            w_out[i] = 0.0;
        }
    }
}

fn solve_damped_symmetric(h: &DMatrix<f64>, g: &DVector<f64>, ridge: f64) -> Option<DVector<f64>> {
    let d = h.nrows();
    let mut a = h.clone();
    for i in 0..d {
        a[(i, i)] += ridge;
    }
    a.solve_linear(g)
}

fn m_step_beta(counts: &[Count], x: &DMatrix<f64>, beta: &mut DVector<f64>, w: &[f64]) -> f64 {
    let n = counts.len();
    let p = x.ncols();
    let mut grad = DVector::zeros(p);
    let mut hess = DMatrix::zeros(p, p);
    for i in 0..n {
        let active = 1.0 - w[i];
        let eta = clamp_linpred(x.row_dot(i, beta));
        let lambda = LogLink::link(eta);
        let r = active * (counts[i].as_f64() - lambda);
        let wt = (active * lambda).max(1e-12);
        for j in 0..p {
            let xij = x[(i, j)];
            grad[j] += xij * r;
            for k in 0..p {
                hess[(j, k)] += wt * xij * x[(i, k)];
            }
        }
    }
    if let Some(step) = solve_damped_symmetric(&hess, &grad, 1e-8) {
        let norm = step.amax();
        let scale = if norm > 2.0 { 2.0 / norm } else { 1.0 };
        *beta += &step * scale;
        norm * scale
    } else {
        0.0
    }
}

fn m_step_alpha(z: &DMatrix<f64>, alpha: &mut DVector<f64>, w: &[f64]) -> f64 {
    let n = z.nrows();
    let q = z.ncols();
    let mut grad = DVector::zeros(q);
    let mut hess = DMatrix::zeros(q, q);
    for i in 0..n {
        let gamma = clamp_linpred(z.row_dot(i, alpha));
        let rho = LogitLink::link(gamma);
        let r = w[i] - rho;
        let wt = (rho * (1.0 - rho)).max(1e-12);
        for j in 0..q {
            let zij = z[(i, j)];
            grad[j] += zij * r;
            for k in 0..q {
                hess[(j, k)] += wt * zij * z[(i, k)];
            }
        }
    }
    if let Some(step) = solve_damped_symmetric(&hess, &grad, 1e-8) {
        let norm = step.amax();
        let scale = if norm > 2.0 { 2.0 / norm } else { 1.0 };
        *alpha += &step * scale;
        norm * scale
    } else {
        0.0
    }
}

fn observed_score_and_info(
    counts: &[Count],
    x: &DMatrix<f64>,
    z: &DMatrix<f64>,
    beta: &DVector<f64>,
    alpha: &DVector<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    let n = counts.len();
    let p = x.ncols();
    let q = z.ncols();
    let d = p + q;
    let mut grad = DVector::zeros(d);
    let mut info = DMatrix::zeros(d, d);
    for i in 0..n {
        let eta = clamp_linpred(x.row_dot(i, beta));
        let gamma = clamp_linpred(z.row_dot(i, alpha));
        let lambda = LogLink::link(eta);
        let rho = LogitLink::link(gamma);
        let (g_eta, g_gam, h_ee, h_gg, h_eg) = if counts[i].value() == 0 {
            let p0 = rho + (1.0 - rho) * (-lambda).exp();
            let w = if p0 > 1e-300 {
                (rho / p0).clamp(0.0, 1.0)
            } else {
                rho
            };
            let one_m_w = 1.0 - w;
            (
                -one_m_w * lambda,
                w - rho,
                one_m_w * lambda * (1.0 - w * lambda),
                rho * (1.0 - rho) - w * one_m_w,
                -w * one_m_w * lambda,
            )
        } else {
            (
                counts[i].as_f64() - lambda,
                -rho,
                lambda,
                rho * (1.0 - rho),
                0.0,
            )
        };
        for j in 0..p {
            let xij = x[(i, j)];
            grad[j] += g_eta * xij;
            for k in 0..p {
                info[(j, k)] += h_ee * xij * x[(i, k)];
            }
            for k in 0..q {
                let c = h_eg * xij * z[(i, k)];
                info[(j, p + k)] += c;
                info[(p + k, j)] += c;
            }
        }
        for j in 0..q {
            let zij = z[(i, j)];
            grad[p + j] += g_gam * zij;
            for k in 0..q {
                info[(p + j, p + k)] += h_gg * zij * z[(i, k)];
            }
        }
    }
    (grad, info)
}

fn invert_information(info: &DMatrix<f64>) -> DMatrix<f64> {
    let d = info.nrows();
    if let Some(inv) = info.clone().try_inverse() {
        return inv;
    }
    let mut reg = info.clone();
    for i in 0..d {
        reg[(i, i)] += 1e-6;
    }
    reg.try_inverse().unwrap_or_else(|| DMatrix::identity(d, d))
}

fn validate_fit_params(max_iter: usize, tol: f64) -> Result<(), ZipError> {
    if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(ZipError::ConvergenceFailed {
            iterations: 0,
            reason: "max_iter must be >= 1 and tol must be finite and positive".to_string(),
        });
    }
    Ok(())
}

impl ZipRegression {
    /// Fits covariate ZIP regression parameters $(\hat{\beta}, \hat{\alpha})$ via the EM algorithm
    /// of Lambert (1992).
    pub fn fit_em(&self, max_iter: usize, tol: f64) -> Result<ZipFitResult, ZipError> {
        let p = self.x_matrix().ncols();
        let q = self.z_matrix().ncols();
        let n = self.counts().len();
        validate_fit_params(max_iter, tol)?;
        let mut beta = DVector::zeros(p);
        let mut alpha = DVector::zeros(q);
        let mean_y = self.counts().iter().map(|c| c.as_f64()).sum::<f64>() / (n as f64);
        if p > 0 {
            beta[0] = mean_y.max(0.1).ln();
        }
        let mut w = vec![0.0_f64; n];
        let mut converged = false;
        let mut iters = 0_usize;
        for iter in 0..max_iter {
            iters = iter + 1;
            posterior_zero_weights(
                self.counts(),
                self.x_matrix(),
                self.z_matrix(),
                &beta,
                &alpha,
                &mut w,
            );
            let db = m_step_beta(self.counts(), self.x_matrix(), &mut beta, &w);
            let da = m_step_alpha(self.z_matrix(), &mut alpha, &w);
            if db + da < tol {
                converged = true;
                break;
            }
        }
        let (_, info) = observed_score_and_info(
            self.counts(),
            self.x_matrix(),
            self.z_matrix(),
            &beta,
            &alpha,
        );
        let ll = self.log_likelihood(&beta, &alpha);
        Ok(ZipFitResult {
            beta,
            alpha,
            log_likelihood: ll,
            covariance: invert_information(&info),
            iterations: iters,
            converged,
        })
    }

    fn backtracking_step(
        &self,
        beta: &DVector<f64>,
        alpha: &DVector<f64>,
        step: &DVector<f64>,
        ll: f64,
    ) -> Option<(DVector<f64>, DVector<f64>, f64, f64)> {
        let p = self.x_matrix().ncols();
        let mut alpha_step = 1.0_f64;
        for _ in 0..12 {
            let cand_b = beta + &(step.rows(0, p) * alpha_step);
            let cand_a = alpha + &(step.rows(p, alpha.len()) * alpha_step);
            let cand_ll = self.log_likelihood(&cand_b, &cand_a);
            if cand_ll.is_finite() && cand_ll >= ll - 1e-12 {
                return Some((cand_b, cand_a, cand_ll, alpha_step));
            }
            alpha_step *= 0.5;
        }
        None
    }

    /// Fits covariate ZIP regression parameters $(\hat{\beta}, \hat{\alpha})$ via EM warm-start
    /// followed by damped Newton-Raphson / Fisher scoring on the observed log-likelihood.
    pub fn fit_mle(&self, max_iter: usize, tol: f64) -> Result<ZipFitResult, ZipError> {
        validate_fit_params(max_iter, tol)?;
        let em_tol = (tol * 10.0).clamp(1e-6, f64::MAX);
        let em = self.fit_em(max_iter.clamp(10, 50), em_tol)?;
        let mut beta = em.beta;
        let mut alpha = em.alpha;
        let mut ll = em.log_likelihood;
        let mut converged = false;
        let mut iters = 0_usize;
        let mut ridge = 1e-8_f64;

        for iter in 0..max_iter {
            iters = iter + 1;
            let (grad, info) = observed_score_and_info(
                self.counts(),
                self.x_matrix(),
                self.z_matrix(),
                &beta,
                &alpha,
            );
            if grad.amax() < tol {
                converged = true;
                break;
            }
            let Some(step) = solve_damped_symmetric(&info, &grad, ridge) else {
                ridge *= 10.0;
                continue;
            };
            let Some((nb, na, nll, alpha_step)) = self.backtracking_step(&beta, &alpha, &step, ll)
            else {
                ridge = (ridge * 10.0).min(1e4);
                continue;
            };
            beta = nb;
            alpha = na;
            ll = nll;
            ridge = (ridge * 0.5).max(1e-10);
            if step.amax() * alpha_step < tol {
                converged = true;
                break;
            }
        }
        let (_, info) = observed_score_and_info(
            self.counts(),
            self.x_matrix(),
            self.z_matrix(),
            &beta,
            &alpha,
        );
        Ok(ZipFitResult {
            beta,
            alpha,
            log_likelihood: ll,
            covariance: invert_information(&info),
            iterations: iters,
            converged,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pure_math::statistics::zip_regression::simple_zip_fit;
    use rand::{Rng, RngExt};

    fn sample_poisson(lambda: f64, rng: &mut impl Rng) -> u32 {
        let l = (-lambda).exp();
        let mut k = 0_u32;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            p *= rng.random::<f64>();
            if p <= l {
                return k - 1;
            }
        }
    }

    #[test]
    fn test_simple_zip_fit_and_mle_recover_true_parameters() {
        let mut rng = oxidize_core::rng::OxidizeRng::new(2026);
        let n = 15_000;
        let true_rho = 0.35;
        let true_lambda = 2.8;
        let mut counts = Vec::with_capacity(n);
        for _ in 0..n {
            if rng.random::<f64>() < true_rho {
                counts.push(Count::new(0));
            } else {
                counts.push(Count::new(sample_poisson(true_lambda, &mut rng)));
            }
        }
        let mom = simple_zip_fit(&counts).unwrap();
        assert!(
            (mom.rho.value() - true_rho).abs() < 2e-2,
            "simple_zip_fit rho={} vs {}",
            mom.rho.value(),
            true_rho
        );
        assert!(
            (mom.lambda.value() - true_lambda).abs() < 5e-2,
            "simple_zip_fit lambda={} vs {}",
            mom.lambda.value(),
            true_lambda
        );

        // Covariate ZIP: log(lambda_i) = 1.2 + 0.5 * x_i, logit(rho_i) = -0.6 + 0.7 * z_i
        let nc = 25_000;
        let mut x_data = Vec::with_capacity(nc * 2);
        let mut z_data = Vec::with_capacity(nc * 2);
        let mut cov_counts = Vec::with_capacity(nc);
        for _ in 0..nc {
            let xv: f64 = rng.random::<f64>() * 2.0 - 1.0;
            let zv: f64 = rng.random::<f64>() * 2.0 - 1.0;
            x_data.push(1.0);
            x_data.push(xv);
            z_data.push(1.0);
            z_data.push(zv);
            let lam = (1.2 + 0.5 * xv).exp();
            let rho = 1.0 / (1.0 + (0.6 - 0.7 * zv).exp());
            if rng.random::<f64>() < rho {
                cov_counts.push(Count::new(0));
            } else {
                cov_counts.push(Count::new(sample_poisson(lam, &mut rng)));
            }
        }
        let x = DMatrix::from_row_slice(nc, 2, &x_data);
        let z = DMatrix::from_row_slice(nc, 2, &z_data);
        let model = ZipRegression::new(cov_counts, x, z).unwrap();
        let mle = model.fit_mle(100, 1e-8).unwrap();
        assert!(mle.converged);
        assert!((mle.beta[0] - 1.2).abs() < 2e-2, "beta0={}", mle.beta[0]);
        assert!((mle.beta[1] - 0.5).abs() < 2e-2, "beta1={}", mle.beta[1]);
        assert!((mle.alpha[0] + 0.6).abs() < 2e-2, "alpha0={}", mle.alpha[0]);
        assert!((mle.alpha[1] - 0.7).abs() < 2e-2, "alpha1={}", mle.alpha[1]);
    }

    #[test]
    fn test_fit_mle_validates_inputs_and_handles_large_finite_tol() {
        let counts = vec![Count::new(0), Count::new(1), Count::new(0), Count::new(2)];
        let x = DMatrix::from_element(4, 1, 1.0);
        let z = DMatrix::from_element(4, 1, 1.0);
        let model = ZipRegression::new(counts, x, z).unwrap();

        assert!(matches!(
            model.fit_mle(0, 1e-6),
            Err(ZipError::ConvergenceFailed { iterations: 0, .. })
        ));
        assert!(matches!(
            model.fit_mle(10, 0.0),
            Err(ZipError::ConvergenceFailed { iterations: 0, .. })
        ));
        assert!(matches!(
            model.fit_mle(10, -1e-6),
            Err(ZipError::ConvergenceFailed { iterations: 0, .. })
        ));
        assert!(matches!(
            model.fit_mle(10, f64::NAN),
            Err(ZipError::ConvergenceFailed { iterations: 0, .. })
        ));
        assert!(matches!(
            model.fit_mle(10, f64::INFINITY),
            Err(ZipError::ConvergenceFailed { iterations: 0, .. })
        ));
        assert!(model.fit_mle(10, f64::MAX).is_ok());
    }
}
