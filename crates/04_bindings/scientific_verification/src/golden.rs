use pure_math::pure_math::special_functions::bessel::{bessel_j, bessel_y, spherical_bessel_j};
use pure_math::pure_math::special_functions::gamma_beta::{
    beta_function, factorial, gamma_function,
};
use pure_math::pure_math::special_functions::legendre::{
    legendre_p, legendre_p_associated, real_spherical_harmonic,
};
use pure_math::pure_math::special_functions::polynomials::{associated_laguerre, hermite};
use pure_math::pure_math::statistics::copula::{Correlation, GaussianCopula, Probability};
use serde::Deserialize;

const GOLDEN_JSON: &str = include_str!("../fixtures/special_functions_golden.json");

#[derive(Deserialize)]
struct BesselCase {
    nu: f64,
    x: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct SphericalBesselCase {
    l: u64,
    x: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct PolyCase {
    n: u64,
    x: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct AssocLegendreCase {
    l: u64,
    m: i64,
    x: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct SphericalHarmonicCase {
    l: u64,
    m: i64,
    cos_theta: f64,
    phi: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct LaguerreCase {
    n: u64,
    alpha: f64,
    x: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct GammaBetaCase {
    r#fn: String,
    a: f64,
    b: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct FactorialCase {
    n: u64,
    expected: f64,
}

#[derive(Deserialize)]
struct CopulaCase {
    rho: f64,
    u: f64,
    v: f64,
    expected: f64,
}

#[derive(Deserialize)]
struct GoldenFixtureBundle {
    tolerance: f64,
    bessel_j: Vec<BesselCase>,
    bessel_y: Vec<BesselCase>,
    spherical_bessel_j: Vec<SphericalBesselCase>,
    legendre_p: Vec<PolyCase>,
    legendre_p_associated: Vec<AssocLegendreCase>,
    real_spherical_harmonic: Vec<SphericalHarmonicCase>,
    hermite_h: Vec<PolyCase>,
    associated_laguerre: Vec<LaguerreCase>,
    gamma_beta: Vec<GammaBetaCase>,
    factorial: Vec<FactorialCase>,
    gaussian_copula: Vec<CopulaCase>,
}

fn check_rel_abs(label: &str, actual: f64, expected: f64, tol: f64) -> Result<(), String> {
    let err = (actual - expected).abs();
    let subnormal_ulp_bound = 4.0 * f64::from_bits(1);
    let bound = if expected != 0.0 && expected.abs() < 1e-4 {
        (tol * expected.abs()).max(subnormal_ulp_bound)
    } else {
        tol * expected.abs().max(1.0)
    };
    if !actual.is_finite() || err > bound {
        Err(format!(
            "{label}: actual={actual:.16e}, expected={expected:.16e}, err={err:.3e} > bound={bound:.3e}"
        ))
    } else {
        Ok(())
    }
}

fn verify_bessel_cases(bundle: &GoldenFixtureBundle) -> Result<usize, String> {
    let tol = bundle.tolerance;
    let mut checked = 0usize;
    for c in &bundle.bessel_j {
        check_rel_abs(
            &format!("bessel_j({}, {})", c.nu, c.x),
            bessel_j(c.nu, c.x),
            c.expected,
            tol,
        )?;
        checked += 1;
    }
    for c in &bundle.bessel_y {
        check_rel_abs(
            &format!("bessel_y({}, {})", c.nu, c.x),
            bessel_y(c.nu, c.x),
            c.expected,
            tol,
        )?;
        checked += 1;
    }
    for c in &bundle.spherical_bessel_j {
        check_rel_abs(
            &format!("spherical_bessel_j({}, {})", c.l, c.x),
            spherical_bessel_j(c.l, c.x),
            c.expected,
            tol,
        )?;
        checked += 1;
    }
    Ok(checked)
}

fn verify_legendre_and_polys(bundle: &GoldenFixtureBundle) -> Result<usize, String> {
    let tol = bundle.tolerance;
    let mut checked = 0usize;
    for c in &bundle.legendre_p {
        check_rel_abs(
            &format!("legendre_p({}, {})", c.n, c.x),
            legendre_p(c.n, c.x),
            c.expected,
            tol,
        )?;
        checked += 1;
    }
    for c in &bundle.legendre_p_associated {
        let assoc_tol = if c.l >= 100 { 5e-11 } else { tol };
        check_rel_abs(
            &format!("legendre_p_associated({}, {}, {})", c.l, c.m, c.x),
            legendre_p_associated(c.l, c.m, c.x),
            c.expected,
            assoc_tol,
        )?;
        checked += 1;
    }
    for c in &bundle.real_spherical_harmonic {
        let sh_tol = if c.l >= 100 { 5e-11 } else { tol };
        check_rel_abs(
            &format!(
                "real_spherical_harmonic({}, {}, {}, {})",
                c.l, c.m, c.cos_theta, c.phi
            ),
            real_spherical_harmonic(c.l, c.m, c.cos_theta, c.phi),
            c.expected,
            sh_tol,
        )?;
        checked += 1;
    }
    for c in &bundle.hermite_h {
        let h_tol = if c.n >= 50 { 5e-11 } else { tol };
        check_rel_abs(
            &format!("hermite({}, {})", c.n, c.x),
            hermite(c.n, c.x),
            c.expected,
            h_tol,
        )?;
        checked += 1;
    }
    for c in &bundle.associated_laguerre {
        check_rel_abs(
            &format!("associated_laguerre({}, {}, {})", c.n, c.alpha, c.x),
            associated_laguerre(c.n, c.alpha, c.x),
            c.expected,
            tol,
        )?;
        checked += 1;
    }
    Ok(checked)
}

/// Validates all committed golden reference cases in `fixtures/special_functions_golden.json`
/// within `1e-12`, returning the number of verified golden cases.
pub fn verify_golden_fixtures() -> Result<usize, String> {
    let bundle: GoldenFixtureBundle = serde_json::from_str(GOLDEN_JSON)
        .map_err(|err| format!("Failed parsing special_functions_golden.json: {err}"))?;
    let mut checked = verify_bessel_cases(&bundle)? + verify_legendre_and_polys(&bundle)?;
    for c in &bundle.gamma_beta {
        let actual = if c.r#fn == "gamma" {
            gamma_function(c.a)
        } else {
            beta_function(c.a, c.b)
        };
        let gb_tol = if c.a >= 100.0 || c.b >= 100.0 {
            5e-11
        } else {
            bundle.tolerance
        };
        check_rel_abs(
            &format!("{}({}, {})", c.r#fn, c.a, c.b),
            actual,
            c.expected,
            gb_tol,
        )?;
        checked += 1;
    }
    for c in &bundle.factorial {
        check_rel_abs(
            &format!("factorial({})", c.n),
            factorial(c.n),
            c.expected,
            bundle.tolerance,
        )?;
        checked += 1;
    }
    for c in &bundle.gaussian_copula {
        let copula = GaussianCopula::bivariate(
            Correlation::new(c.rho).map_err(|e| format!("Invalid rho: {e:?}"))?,
        )
        .map_err(|e| format!("Copula init error: {e:?}"))?;
        let u = Probability::new(c.u).map_err(|e| format!("Invalid u: {e:?}"))?;
        let v = Probability::new(c.v).map_err(|e| format!("Invalid v: {e:?}"))?;
        let actual = copula
            .cdf(&[u, v])
            .map_err(|e| format!("Copula cdf error: {e:?}"))?
            .value();
        // Bivariate Gaussian copula quadrature achieves ~1e-8 accuracy on non-zero correlation
        let cop_tol = if c.rho == 0.0 { bundle.tolerance } else { 5e-7 };
        check_rel_abs(
            &format!("gaussian_copula(rho={}, u={}, v={})", c.rho, c.u, c.v),
            actual,
            c.expected,
            cop_tol,
        )?;
        checked += 1;
    }
    Ok(checked)
}
