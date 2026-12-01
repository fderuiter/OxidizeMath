#!/usr/bin/env python3
"""Offline Golden Fixture Generator for OxidizeMath Scientific Verification (Tier 3).

Generates `crates/04_bindings/scientific_verification/fixtures/special_functions_golden.json`
using 150-digit arbitrary-precision Decimal arithmetic.
Requires zero network access and zero third-party Python packages.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 160


def dec_pi() -> Decimal:
    """Computes pi to 150 digits via Machin's formula."""
    def arctan_inv(m: int) -> Decimal:
        m_dec = Decimal(m)
        m2 = m_dec * m_dec
        term = Decimal(1) / m_dec
        total = term
        k = 1
        while True:
            term /= -m2
            delta = term / Decimal(2 * k + 1)
            if abs(delta) < Decimal("1e-155"):
                break
            total += delta
            k += 1
        return total

    return Decimal(4) * (Decimal(4) * arctan_inv(5) - arctan_inv(239))


PI = dec_pi()

EULER_GAMMA = Decimal(
    "0.577215664901532860606512090082402431042159335939923598805767"
    "234884867726777664670936947063291746749514631447249807082481"
)


def dec_sin_cos(x: Decimal) -> tuple[Decimal, Decimal]:
    x_red = x % (Decimal(2) * PI)
    sin_x = Decimal(0)
    cos_x = Decimal(0)
    t_sin = x_red
    t_cos = Decimal(1)
    k = 0
    while True:
        sin_x += t_sin
        cos_x += t_cos
        if abs(t_sin) < Decimal("1e-152") and abs(t_cos) < Decimal("1e-152"):
            break
        k += 1
        t_cos = -t_cos * x_red * x_red / Decimal((2 * k - 1) * (2 * k))
        t_sin = -t_sin * x_red * x_red / Decimal((2 * k) * (2 * k + 1))
    return sin_x, cos_x


def dec_factorial(n: int) -> Decimal:
    res = Decimal(1)
    for k in range(2, n + 1):
        res *= Decimal(k)
    return res


def dec_bessel_j_int(n: int, x: Decimal) -> Decimal:
    if n < 0:
        val = dec_bessel_j_int(-n, x)
        return -val if (-n) % 2 == 1 else val
    if x < 0:
        val = dec_bessel_j_int(n, -x)
        return -val if n % 2 == 1 else val
    half = x / Decimal(2)
    neg_q = -(half * half)
    fact = dec_factorial(n)
    term = (half ** n) / fact
    total = term
    m = 1
    while True:
        term = term * neg_q / (Decimal(m) * Decimal(m + n))
        if abs(term) < Decimal("1e-148") * max(Decimal(1), abs(total)):
            if m > n + 10:
                break
        if term == Decimal(0):
            break
        total += term
        m += 1
    return total


def dec_spherical_bessel_j(l_ord: int, x: Decimal) -> Decimal:
    if x == Decimal(0):
        return Decimal(1) if l_ord == 0 else Decimal(0)
    if x < Decimal(0):
        val = dec_spherical_bessel_j(l_ord, -x)
        return -val if l_ord % 2 == 1 else val
    if x > Decimal(2 * l_ord + 6):
        sin_x, cos_x = dec_sin_cos(x)
        j0 = sin_x / x
        if l_ord == 0:
            return j0
        j1 = sin_x / (x * x) - cos_x / x
        if l_ord == 1:
            return j1
        jm1, jc = j0, j1
        for k_idx in range(1, l_ord):
            jp1 = (Decimal(2 * k_idx + 1) / x) * jc - jm1
            jm1, jc = jc, jp1
        return jc
    dbl_fact = Decimal(1)
    for m in range(1, 2 * l_ord + 2, 2):
        dbl_fact *= Decimal(m)
    term = (x ** l_ord) / dbl_fact
    total = term
    neg_half_x2 = -(x * x) / Decimal(2)
    m = 1
    while True:
        term = term * neg_half_x2 / (Decimal(m) * Decimal(2 * l_ord + 2 * m + 1))
        if abs(term) <= abs(total) * Decimal("1e-150") or term == Decimal(0):
            break
        total += term
        m += 1
    return total


def dec_spherical_bessel_y(l_ord: int, x: Decimal) -> Decimal:
    sin_x, cos_x = dec_sin_cos(x)
    y0 = -cos_x / x
    if l_ord == 0:
        return y0
    y1 = -cos_x / (x * x) - sin_x / x
    if l_ord == 1:
        return y1
    ym1, yc = y0, y1
    for k_idx in range(1, l_ord):
        yp1 = (Decimal(2 * k_idx + 1) / x) * yc - ym1
        ym1, yc = yc, yp1
    return yc


def dec_bessel_y_int(n: int, x: Decimal) -> Decimal:
    if n < 0:
        val = dec_bessel_y_int(-n, x)
        return -val if (-n) % 2 == 1 else val
    half = x / Decimal(2)
    ln_half = half.ln()
    j_n = dec_bessel_j_int(n, x)
    s1 = (Decimal(2) / PI) * ln_half * j_n

    s2 = Decimal(0)
    if n > 0:
        inv_half = Decimal(1) / half
        for k in range(n):
            num = dec_factorial(n - k - 1)
            den = dec_factorial(k)
            s2 += (num / den) * (inv_half ** (n - 2 * k))
        s2 = -(s2 / PI)

    def harmonic(m_val: int) -> Decimal:
        h = Decimal(0)
        for j in range(1, m_val + 1):
            h += Decimal(1) / Decimal(j)
        return h

    neg_q = -(half * half)
    pow_term = (half ** n) / dec_factorial(n)
    s3 = Decimal(0)
    k = 0
    while True:
        psi_sum = -Decimal(2) * EULER_GAMMA + harmonic(k) + harmonic(k + n)
        s3 += pow_term * psi_sum
        if k > 10 and (abs(pow_term) <= Decimal("1e-148") * max(Decimal(1), abs(s3)) or pow_term == Decimal(0)):
            break
        k += 1
        pow_term = pow_term * neg_q / (Decimal(k) * Decimal(k + n))
    return s1 + s2 - (s3 / PI)


def legendre_exact(n: int, x: Decimal) -> Decimal:
    if n == 0:
        return Decimal(1)
    if n == 1:
        return x
    p_nm2 = Decimal(1)
    p_nm1 = x
    for k in range(2, n + 1):
        p_k = (Decimal(2 * k - 1) * x * p_nm1 - Decimal(k - 1) * p_nm2) / Decimal(k)
        p_nm2, p_nm1 = p_nm1, p_k
    return p_nm1


def assoc_legendre_exact(l_deg: int, m_ord: int, x: Decimal) -> Decimal:
    abs_m = abs(m_ord)
    if abs_m > l_deg:
        return Decimal(0)
    sin_th = (Decimal(1) - x * x).sqrt()
    if abs_m > 0 and sin_th == Decimal(0):
        return Decimal(0)
    p_mm = Decimal(1)
    for k in range(1, abs_m + 1):
        p_mm *= -Decimal(2 * k - 1) * sin_th
    if l_deg == abs_m:
        p_pos = p_mm
    else:
        p_m1m = x * Decimal(2 * abs_m + 1) * p_mm
        if l_deg == abs_m + 1:
            p_pos = p_m1m
        else:
            p_prev, p_curr = p_mm, p_m1m
            for ll in range(abs_m + 2, l_deg + 1):
                p_next = (x * Decimal(2 * ll - 1) * p_curr - Decimal(ll + abs_m - 1) * p_prev) / Decimal(ll - abs_m)
                p_prev, p_curr = p_curr, p_next
            p_pos = p_curr
    if m_ord >= 0:
        return p_pos
    sign = Decimal(-1) if abs_m % 2 == 1 else Decimal(1)
    ratio = dec_factorial(l_deg - abs_m) / dec_factorial(l_deg + abs_m)
    return sign * ratio * p_pos


def real_spherical_harmonic_exact(l_deg: int, m_ord: int, cos_theta: Decimal, phi: Decimal) -> Decimal:
    abs_m = abs(m_ord)
    # Compute orthonormal \bar{P}_l^{|m|} directly in 160-digit Decimal (never overflows/underflows Decimal!)
    sin_th = (Decimal(1) - cos_theta * cos_theta).sqrt()
    if abs_m > 0 and sin_th == Decimal(0):
        return Decimal(0)
    p_mm = (Decimal(1) / (Decimal(4) * PI)).sqrt()
    for k in range(1, abs_m + 1):
        p_mm *= (Decimal(2 * k - 1) / Decimal(2 * k)).sqrt() * sin_th
    p_mm *= Decimal(2 * abs_m + 1).sqrt()
    if l_deg == abs_m:
        p_bar = p_mm
    else:
        p_prev = p_mm
        p_curr = cos_theta * Decimal(2 * abs_m + 3).sqrt() * p_mm
        for ll in range(abs_m + 2, l_deg + 1):
            denom = Decimal((ll - abs_m) * (ll + abs_m))
            a_lm = (Decimal((2 * ll - 1) * (2 * ll + 1)) / denom).sqrt()
            b_lm = (Decimal((2 * ll + 1) * (ll - 1 - abs_m) * (ll - 1 + abs_m)) / (Decimal(2 * ll - 3) * denom)).sqrt()
            p_prev, p_curr = p_curr, a_lm * cos_theta * p_curr - b_lm * p_prev
        p_bar = p_curr
    if m_ord == 0:
        return p_bar
    sin_mphi, cos_mphi = dec_sin_cos(Decimal(abs_m) * phi)
    ang = cos_mphi if m_ord > 0 else sin_mphi
    return Decimal(2).sqrt() * p_bar * ang


def hermite_phys_exact(n: int, x: Decimal) -> Decimal:
    if n == 0:
        return Decimal(1)
    if n == 1:
        return Decimal(2) * x
    if x == Decimal(0):
        if n % 2 == 1:
            return Decimal(0)
        half = n // 2
        sign = Decimal(-1) if half % 2 == 1 else Decimal(1)
        return sign * (dec_factorial(n) / dec_factorial(half))
    h_nm2 = Decimal(1)
    h_nm1 = Decimal(2) * x
    for k in range(2, n + 1):
        h_k = Decimal(2) * x * h_nm1 - Decimal(2 * (k - 1)) * h_nm2
        h_nm2, h_nm1 = h_nm1, h_k
    return h_nm1


def assoc_laguerre_exact(n: int, alpha: Decimal, x: Decimal) -> Decimal:
    if n == 0:
        return Decimal(1)
    if n == 1:
        return Decimal(1) + alpha - x
    l_nm2 = Decimal(1)
    l_nm1 = Decimal(1) + alpha - x
    for k in range(2, n + 1):
        l_k = ((Decimal(2 * k - 1) + alpha - x) * l_nm1 - (Decimal(k - 1) + alpha) * l_nm2) / Decimal(k)
        l_nm2, l_nm1 = l_nm1, l_k
    return l_nm1


def build_fixtures() -> dict:
    bessel_j_cases = []
    for n in [0, 1, 2, 5]:
        for x_str in ["0.25", "1.5", "5.0", "15.0", "25.0", "40.0", "50.0", "100.0"]:
            val = dec_bessel_j_int(n, Decimal(x_str))
            bessel_j_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    for l_ord in [0, 1, 2]:
        for x_str in ["0.5", "5.0", "40.0", "50.0"]:
            xd = Decimal(x_str)
            jl = dec_spherical_bessel_j(l_ord, xd)
            j_half = ((Decimal(2) * xd / PI).sqrt()) * jl
            bessel_j_cases.append({"nu": l_ord + 0.5, "x": float(x_str), "expected": float(j_half)})
    # Negative integer, negative half-integer, high-order, negative-x, and tiny/subnormal-x cases
    for n in [-1, -2, -5]:
        for x_str in ["0.25", "1.5", "25.0", "50.0"]:
            val = dec_bessel_j_int(n, Decimal(x_str))
            bessel_j_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    for n, x_str in [(1, "-1.5"), (2, "-1.5"), (25, "1.5"), (25, "5.0"), (25, "25.0"), (30, "40.0")]:
        val = dec_bessel_j_int(n, Decimal(x_str))
        bessel_j_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    for n, x_str in [(0, "1e-10"), (1, "1e-10"), (2, "1e-12"), (1, "1e-310")]:
        val = dec_bessel_j_int(n, Decimal(x_str))
        bessel_j_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    # J_{-(l + 1/2)}(x) = (-1)^(l+1) sqrt(2x/pi) y_l(x)
    for l_ord in [0, 1, 2]:
        for x_str in ["0.5", "5.0", "40.0"]:
            xd = Decimal(x_str)
            yl = dec_spherical_bessel_y(l_ord, xd)
            sign = Decimal(-1) if (l_ord + 1) % 2 == 1 else Decimal(1)
            j_neg_half = sign * ((Decimal(2) * xd / PI).sqrt()) * yl
            bessel_j_cases.append({"nu": -(l_ord + 0.5), "x": float(x_str), "expected": float(j_neg_half)})

    bessel_y_cases = []
    for n in [0, 1, 2]:
        for x_str in ["0.5", "2.0", "10.0", "25.0", "40.0", "50.0", "100.0"]:
            val = dec_bessel_y_int(n, Decimal(x_str))
            bessel_y_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    for n, x_str in [(-1, "0.5"), (-1, "2.0"), (-2, "0.5"), (-2, "40.0"), (25, "5.0"), (25, "25.0"), (25, "40.0")]:
        val = dec_bessel_y_int(n, Decimal(x_str))
        bessel_y_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    for n, x_str in [(0, "1e-10"), (0, "1e-100"), (0, "1e-310"), (1, "1e-10")]:
        val = dec_bessel_y_int(n, Decimal(x_str))
        bessel_y_cases.append({"nu": float(n), "x": float(x_str), "expected": float(val)})
    # Y_{-(l + 1/2)}(x) = (-1)^l sqrt(2x/pi) j_l(x)
    for l_ord, x_str in [(0, "0.5"), (0, "5.0"), (0, "1e-12"), (1, "0.5"), (1, "40.0")]:
        xd = Decimal(x_str)
        jl = dec_spherical_bessel_j(l_ord, xd)
        sign = Decimal(-1) if l_ord % 2 == 1 else Decimal(1)
        y_neg_half = sign * ((Decimal(2) * xd / PI).sqrt()) * jl
        bessel_y_cases.append({"nu": -(l_ord + 0.5), "x": float(x_str), "expected": float(y_neg_half)})

    spherical_bessel_cases = []
    for l_ord in [0, 1, 2, 3]:
        for x_str in ["0.3", "2.5", "12.0", "40.0", "50.0"]:
            val = dec_spherical_bessel_j(l_ord, Decimal(x_str))
            spherical_bessel_cases.append({"l": l_ord, "x": float(x_str), "expected": float(val)})
    for l_ord, x_str in [(0, "1e-10"), (1, "1e-10"), (1, "-1e-10"), (2, "1e-12"), (2, "-1e-12"), (3, "1e-10"), (1, "1e-310")]:
        val = dec_spherical_bessel_j(l_ord, Decimal(x_str))
        spherical_bessel_cases.append({"l": l_ord, "x": float(x_str), "expected": float(val)})

    legendre_cases = []
    for n in [0, 1, 2, 3, 5, 8]:
        for x_str in ["-0.85", "-0.25", "0.0", "0.4", "0.95"]:
            val = legendre_exact(n, Decimal(x_str))
            legendre_cases.append({"n": n, "x": float(x_str), "expected": float(val)})

    legendre_assoc_cases = []
    for l_deg, m_ord, x_str in [
        (2, 1, "0.4"),
        (2, -1, "0.4"),
        (4, -3, "-0.35"),
        (5, 4, "0.6"),
        (5, -4, "0.6"),
        (100, -100, "0.0"),
        (100, 100, "0.0"),
        (120, -95, "0.35"),
        (155, -155, "0.0"),
        (160, 155, "0.92"),
        (200, 200, "1.0"),
    ]:
        val = assoc_legendre_exact(l_deg, m_ord, Decimal(x_str))
        legendre_assoc_cases.append({"l": l_deg, "m": m_ord, "x": float(x_str), "expected": float(val)})

    spherical_harmonic_cases = []
    for l_deg, m_ord, ct_str, phi_str in [
        (0, 0, "0.3", "1.1"),
        (1, -1, "0.5", "0.7"),
        (2, 2, "-0.4", "0.3"),
        (3, -2, "0.25", "1.2"),
        (100, 100, "0.0", "0.01"),
        (100, -100, "0.15", "0.02"),
        (200, 180, "0.3", "0.01"),
        (500, -500, "0.0", "0.003"),
        (1000, 1000, "0.0", "0.0"),
    ]:
        val = real_spherical_harmonic_exact(l_deg, m_ord, Decimal(ct_str), Decimal(phi_str))
        spherical_harmonic_cases.append(
            {"l": l_deg, "m": m_ord, "cos_theta": float(ct_str), "phi": float(phi_str), "expected": float(val)}
        )

    hermite_cases = []
    for n in [0, 1, 2, 4, 6]:
        for x_str in ["-1.5", "0.0", "0.75", "2.25"]:
            val = hermite_phys_exact(n, Decimal(x_str))
            hermite_cases.append({"n": n, "x": float(x_str), "expected": float(val)})
    for n, x_str in [(50, "0.0"), (260, "0.0"), (271, "0.0"), (1001, "0.0"), (271, "1e-310")]:
        val = hermite_phys_exact(n, Decimal(x_str))
        hermite_cases.append({"n": n, "x": float(x_str), "expected": float(val)})

    laguerre_cases = []
    for n in [0, 1, 3, 5]:
        for alpha_str in ["0.0", "0.5", "2.0"]:
            for x_str in ["0.2", "1.5", "4.0"]:
                val = assoc_laguerre_exact(n, Decimal(alpha_str), Decimal(x_str))
                laguerre_cases.append(
                    {"n": n, "alpha": float(alpha_str), "x": float(x_str), "expected": float(val)}
                )

    gamma_beta_cases = [
        {"fn": "gamma", "a": 0.5, "b": 0.0, "expected": float(PI.sqrt())},
        {"fn": "gamma", "a": 1.5, "b": 0.0, "expected": float(Decimal("0.5") * PI.sqrt())},
        {"fn": "gamma", "a": 5.0, "b": 0.0, "expected": 24.0},
        {"fn": "gamma", "a": 6.5, "b": 0.0, "expected": float(Decimal("10395") / Decimal("64") * PI.sqrt())},
        {"fn": "gamma", "a": -0.5, "b": 0.0, "expected": float(Decimal("-2") * PI.sqrt())},
        {"fn": "gamma", "a": -1.5, "b": 0.0, "expected": float((Decimal(4) / Decimal(3)) * PI.sqrt())},
        {"fn": "gamma", "a": -2.5, "b": 0.0, "expected": float((Decimal(-8) / Decimal(15)) * PI.sqrt())},
        {"fn": "gamma", "a": 150.0, "b": 0.0, "expected": float(dec_factorial(149))},
        {"fn": "gamma", "a": 170.0, "b": 0.0, "expected": float(dec_factorial(169))},
        {"fn": "gamma", "a": 171.0, "b": 0.0, "expected": float(dec_factorial(170))},
        {"fn": "beta", "a": 0.5, "b": 0.5, "expected": float(PI)},
        {"fn": "beta", "a": 2.0, "b": 3.0, "expected": float(Decimal(1) / Decimal(12))},
        {"fn": "beta", "a": 3.5, "b": 1.5, "expected": float(Decimal(5) * PI / Decimal(128))},
        {"fn": "beta", "a": -0.5, "b": 1.5, "expected": float(-PI)},
        {"fn": "beta", "a": -1.5, "b": 0.5, "expected": 0.0},
        {"fn": "beta", "a": 0.5, "b": -0.5, "expected": 0.0},
        {
            "fn": "beta",
            "a": 100.0,
            "b": 100.0,
            "expected": float(dec_factorial(99) * dec_factorial(99) / dec_factorial(199)),
        },
    ]

    factorial_cases = [
        {"n": n, "expected": float(dec_factorial(n))}
        for n in [0, 1, 5, 10, 20, 50, 100, 169, 170]
    ]

    copula_cases = [
        {"rho": 0.0, "u": 0.3, "v": 0.7, "expected": 0.21},
        {"rho": 0.5, "u": 0.5, "v": 0.5, "expected": 0.25 + math.asin(0.5) / (2.0 * math.pi)},
        {"rho": -0.5, "u": 0.5, "v": 0.5, "expected": 0.25 + math.asin(-0.5) / (2.0 * math.pi)},
        {"rho": 0.8, "u": 0.5, "v": 0.5, "expected": 0.25 + math.asin(0.8) / (2.0 * math.pi)},
        {"rho": -0.8, "u": 0.5, "v": 0.5, "expected": 0.25 + math.asin(-0.8) / (2.0 * math.pi)},
    ]

    return {
        "schema_version": "1.0.0",
        "generator": "scripts/fixtures/generate_golden_fixtures.py (150-digit Decimal reference)",
        "tolerance": 1e-12,
        "bessel_j": bessel_j_cases,
        "bessel_y": bessel_y_cases,
        "spherical_bessel_j": spherical_bessel_cases,
        "legendre_p": legendre_cases,
        "legendre_p_associated": legendre_assoc_cases,
        "real_spherical_harmonic": spherical_harmonic_cases,
        "hermite_h": hermite_cases,
        "associated_laguerre": laguerre_cases,
        "gamma_beta": gamma_beta_cases,
        "factorial": factorial_cases,
        "gaussian_copula": copula_cases,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    tiered_dir = repo_root / "crates" / "04_bindings" / "scientific_verification" / "fixtures"
    out_path = (
        tiered_dir / "special_functions_golden.json"
        if tiered_dir.parent.exists()
        else repo_root / "crates" / "scientific_verification" / "fixtures" / "special_functions_golden.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_fixtures()
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    total_cases = sum(len(v) for k, v in payload.items() if isinstance(v, list))
    print(f"Wrote {total_cases} golden reference cases to {out_path}")


if __name__ == "__main__":
    main()
