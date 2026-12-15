// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Cyclic complex Hermitian Jacobi eigensolver ($A = V \Lambda V^H$, $A^H = A$, $\Lambda \subset \mathbb{R}$)
//! generic over [`Scalar`] and [`SolverWorkspace`].

use crate::scalar::{Complex, Scalar};
use crate::types::{LinalgError, SolverWorkspace, carve_scalars, mat_idx};

/// Workspace scalar (`T`) element count required by [`hermitian_eigen_jacobi`] for an `n x n`
/// complex Hermitian matrix.
/// `[cite:engine_linalg]`
#[inline]
#[must_use]
pub const fn hermitian_eigen_workspace_len(n: usize) -> usize {
    2 * n * n
}

fn load_hermitian_symmetrized<T: Scalar>(
    a: &[Complex<T>],
    work: &mut [T],
    n: usize,
) -> Result<T, LinalgError> {
    let mut scale = T::ZERO;
    for z in a {
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(LinalgError::InvalidInput);
        }
    }
    let a_view = math_scalars::MatrixView::new(a, n, n);
    for r in 0..n {
        let diag = a_view[math_scalars::RowCol::new(r, r)].re;
        scale = scale.max(diag.abs());
        let d_off = 2 * math_scalars::RowCol::new(r, r).flat_index(n);
        work[d_off] = diag;
        work[d_off + 1] = T::ZERO;
        for c in (r + 1)..n {
            let rc = math_scalars::RowCol::new(r, c);
            let cr = rc.transpose();
            let upper = a_view[rc];
            let lower = a_view[cr];
            let re = T::HALF * upper.re + T::HALF * lower.re;
            let im = T::HALF * upper.im - T::HALF * lower.im;
            scale = scale.max(re.abs()).max(im.abs());
            let u_off = 2 * rc.flat_index(n);
            let l_off = 2 * cr.flat_index(n);
            work[u_off] = re;
            work[u_off + 1] = im;
            work[l_off] = re;
            work[l_off + 1] = -im;
        }
    }
    Ok(scale)
}

#[allow(clippy::too_many_arguments)]
fn apply_hermitian_rotation<T: Scalar>(
    work: &mut [T],
    eigvecs: &mut [Complex<T>],
    n: usize,
    p: usize,
    q: usize,
    c: T,
    s: T,
    ph_re: T,
    ph_im: T,
) {
    // s * e^{i theta} = (s * ph_re, s * ph_im); s * e^{-i theta} = (s * ph_re, -s * ph_im)
    let (se_re, se_im) = (s * ph_re, s * ph_im);
    for k in 0..n {
        if k != p && k != q {
            let kp = 2 * mat_idx(k, p, n);
            let kq = 2 * mat_idx(k, q, n);
            let (wkp_re, wkp_im) = (work[kp], work[kp + 1]);
            let (wkq_re, wkq_im) = (work[kq], work[kq + 1]);
            let new_kp_re = c * wkp_re - (se_re * wkq_re + se_im * wkq_im);
            let new_kp_im = c * wkp_im - (se_re * wkq_im - se_im * wkq_re);
            let new_kq_re = (se_re * wkp_re - se_im * wkp_im) + c * wkq_re;
            let new_kq_im = (se_re * wkp_im + se_im * wkp_re) + c * wkq_im;
            work[kp] = new_kp_re;
            work[kp + 1] = new_kp_im;
            work[kq] = new_kq_re;
            work[kq + 1] = new_kq_im;
            let pk = 2 * mat_idx(p, k, n);
            let qk = 2 * mat_idx(q, k, n);
            work[pk] = new_kp_re;
            work[pk + 1] = -new_kp_im;
            work[qk] = new_kq_re;
            work[qk + 1] = -new_kq_im;
        }
        let vp = eigvecs[mat_idx(k, p, n)];
        let vq = eigvecs[mat_idx(k, q, n)];
        eigvecs[mat_idx(k, p, n)] = Complex::new(
            c * vp.re - (se_re * vq.re + se_im * vq.im),
            c * vp.im - (se_re * vq.im - se_im * vq.re),
        );
        eigvecs[mat_idx(k, q, n)] = Complex::new(
            (se_re * vp.re - se_im * vp.im) + c * vq.re,
            (se_re * vp.im + se_im * vp.re) + c * vq.im,
        );
    }
}

fn hermitian_jacobi_sweep<T: Scalar>(
    work: &mut [T],
    eigvecs: &mut [Complex<T>],
    n: usize,
    tol: T,
) -> T {
    let mut max_off = T::ZERO;
    for p in 0..n {
        for q in (p + 1)..n {
            let pq = 2 * mat_idx(p, q, n);
            let (apq_re, apq_im) = (work[pq], work[pq + 1]);
            let r = apq_re.hypot(apq_im);
            max_off = max_off.max(r);
            if r <= tol {
                continue;
            }
            let pp = 2 * mat_idx(p, p, n);
            let qq = 2 * mat_idx(q, q, n);
            let app = work[pp];
            let aqq = work[qq];
            let tau = (aqq - app) / (T::TWO * r);
            let t = if tau >= T::ZERO {
                T::ONE / (tau + T::ONE.hypot(tau))
            } else {
                -T::ONE / (-tau + T::ONE.hypot(tau))
            };
            let c = T::ONE / T::ONE.hypot(t);
            let s = t * c;
            let (ph_re, ph_im) = (apq_re / r, apq_im / r);

            work[pp] = app - t * r;
            work[qq] = aqq + t * r;
            work[pq] = T::ZERO;
            work[pq + 1] = T::ZERO;
            let qp = 2 * mat_idx(q, p, n);
            work[qp] = T::ZERO;
            work[qp + 1] = T::ZERO;
            apply_hermitian_rotation(work, eigvecs, n, p, q, c, s, ph_re, ph_im);
        }
    }
    max_off
}

fn sort_eigenpairs_ascending<T: Scalar>(eigvals: &mut [T], eigvecs: &mut [Complex<T>], n: usize) {
    for i in 0..n {
        let mut min_idx = i;
        for j in (i + 1)..n {
            if eigvals[j] < eigvals[min_idx] {
                min_idx = j;
            }
        }
        if min_idx != i {
            eigvals.swap(i, min_idx);
            for r in 0..n {
                eigvecs.swap(mat_idx(r, i, n), mat_idx(r, min_idx, n));
            }
        }
    }
}

/// Computes all real eigenvalues (sorted ascending) and unitary eigenvectors of a complex Hermitian
/// `n x n` row-major matrix $A$ ($A^H = A$) via cyclic unitary Jacobi rotations.
/// `[cite:advanced_linear_algebra]`
///
/// ## Mathematical Formulation
/// Factorizes the Hermitian matrix $A = \frac{1}{2}(A + A^H) \in \mathbb{C}^{n \times n}$ as
/// $$A = V \Lambda V^H, \quad V^H V = I_n, \quad \Lambda = \operatorname{diag}(\lambda_0, \dots, \lambda_{n-1}) \in \mathbb{R}^{n \times n},$$
/// with $\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$, eliminating each off-diagonal pair
/// $W_{pq} = r e^{i\theta}$ via the determinant-1 unitary plane rotation
/// $U_{pq} = \begin{pmatrix} c & s e^{i\theta} \\ -s e^{-i\theta} & c \end{pmatrix}$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(S n^3)$ with quadratic asymptotic convergence ($S \le 6$–$10$ sweeps typically).
/// - **Space**: $2 n^2$ real scalars carved from `ws` (`0` heap allocations).
///
/// ## Error Bounds & Conditioning
/// Unitary similarity transformations preserve $\|W\|_F$ to machine precision, yielding backward
/// stability $\|A V - V \Lambda\|_F \le \mathcal{O}(n \varepsilon \|A\|_F)$ and $\|V^H V - I\|_F \le \mathcal{O}(n \varepsilon)$.
///
/// # Examples
/// ```rust
/// use engine_linalg::{
///     LinalgWorkspace, hermitian_eigen_jacobi, hermitian_eigen_workspace_len,
/// };
/// use engine_linalg::scalar::Complex;
///
/// let a = [
///     Complex::new(3.0_f64, 0.0),
///     Complex::new(1.0, -2.0),
///     Complex::new(1.0, 2.0),
///     Complex::new(3.0, 0.0),
/// ];
/// let mut vals = [0.0_f64; 2];
/// let mut vecs = [Complex::new(0.0, 0.0); 4];
/// let mut buf = [0.0_f64; hermitian_eigen_workspace_len(2)];
/// let mut ws = LinalgWorkspace::new(&mut buf);
/// hermitian_eigen_jacobi(&a, 2, &mut vals, &mut vecs, 50, &mut ws).unwrap();
/// assert!((vals[0] - (3.0 - 5.0_f64.sqrt())).abs() < 1.0e-12);
/// assert!((vals[1] - (3.0 + 5.0_f64.sqrt())).abs() < 1.0e-12);
/// ```
pub fn hermitian_eigen_jacobi<T: Scalar>(
    a: &[Complex<T>],
    n: usize,
    eigvals: &mut [T],
    eigvecs: &mut [Complex<T>],
    max_sweeps: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    if n.checked_mul(n) != Some(a.len()) || eigvals.len() != n || eigvecs.len() != a.len() {
        return Err(LinalgError::DimensionMismatch);
    }
    if n == 0 {
        return Ok(());
    }
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let work = carve_scalars::<T>(&mut cur, hermitian_eigen_workspace_len(n))?;
    let scale = load_hermitian_symmetrized(a, work, n)?;

    eigvecs.fill(Complex::new(T::ZERO, T::ZERO));
    for i in 0..n {
        eigvecs[mat_idx(i, i, n)] = Complex::new(T::ONE, T::ZERO);
    }
    if n == 1 {
        eigvals[0] = work[0];
        return Ok(());
    }

    if scale > T::ZERO {
        for slot in work.iter_mut() {
            *slot /= scale;
        }
    }

    let tol = T::DEFAULT_TOL_SCALE * T::EPSILON;
    let mut converged = false;
    for _ in 0..max_sweeps {
        if hermitian_jacobi_sweep(work, eigvecs, n, tol) <= tol {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(LinalgError::NonConvergence);
    }
    for i in 0..n {
        eigvals[i] = if scale > T::ZERO {
            work[2 * mat_idx(i, i, n)] * scale
        } else {
            T::ZERO
        };
    }
    sort_eigenpairs_ascending(eigvals, eigvecs, n);
    Ok(())
}
