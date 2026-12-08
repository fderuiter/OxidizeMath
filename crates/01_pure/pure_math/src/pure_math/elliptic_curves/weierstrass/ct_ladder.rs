//! Constant-time projective short-Weierstrass elliptic curve arithmetic and scalar ladders.
//!
//! Operates over [`MontgomeryContext`] and [`MontgomeryLimbs`] using Jacobian coordinates
//! $(X : Y : Z)$ representing affine $(X/Z^2, Y/Z^3)$ with branch-free conditional selection
//! so scalar multiplication does not branch on secret scalar bits.

use crate::pure_math::algebra::fields::{MontgomeryContext, MontgomeryLimbs};
use crate::pure_math::elliptic_curves::EllipticCurveError;

/// Projective Jacobian point $(X : Y : Z)$ on a short-Weierstrass curve over $\mathbb{F}_p$.
///
/// The point at infinity $\mathcal{O}$ is represented with $Z = 0$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectivePoint<const LIMBS: usize> {
    /// Jacobian $X$ coordinate in Montgomery form.
    pub x: MontgomeryLimbs<LIMBS>,
    /// Jacobian $Y$ coordinate in Montgomery form.
    pub y: MontgomeryLimbs<LIMBS>,
    /// Jacobian $Z$ coordinate in Montgomery form (`0` encodes infinity).
    pub z: MontgomeryLimbs<LIMBS>,
}

impl<const LIMBS: usize> ProjectivePoint<LIMBS> {
    /// Returns the point at infinity $\mathcal{O} = (0 : 1 : 0)$ in Montgomery form.
    #[inline]
    #[must_use]
    pub fn infinity(ctx: &MontgomeryContext<LIMBS>) -> Self {
        Self {
            x: MontgomeryLimbs::zero(),
            y: ctx.one(),
            z: MontgomeryLimbs::zero(),
        }
    }

    /// Constructs a finite Jacobian point $(x : y : 1)$ from canonical residue limbs.
    #[inline]
    #[must_use]
    pub fn from_affine(ctx: &MontgomeryContext<LIMBS>, x: [u64; LIMBS], y: [u64; LIMBS]) -> Self {
        Self {
            x: ctx.to_montgomery(x),
            y: ctx.to_montgomery(y),
            z: ctx.one(),
        }
    }

    /// Returns `1` when this point is $\mathcal{O}$ ($Z = 0$), else `0`, in constant time.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn ct_is_infinity(&self) -> u64 {
        let flag = self.z.ct_is_zero();
        debug_assert!(flag <= 1, "infinity flag must be boolean");
        debug_assert!(LIMBS > 0, "point must have positive limb count");
        flag
    }

    /// Constant-time point selection: returns `if_true` when `choice & 1 == 1`, else `if_false`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn ct_select(if_false: Self, if_true: Self, choice: u64) -> Self {
        debug_assert!(LIMBS > 0, "ct_select requires positive limb count");
        let out = Self {
            x: MontgomeryLimbs::ct_select(if_false.x, if_true.x, choice),
            y: MontgomeryLimbs::ct_select(if_false.y, if_true.y, choice),
            z: MontgomeryLimbs::ct_select(if_false.z, if_true.z, choice),
        };
        debug_assert!(out.z.limbs.len() == LIMBS, "limb count invariant");
        out
    }

    /// Constant-time conditional swap of `a` and `b` when `choice & 1 == 1`.
    #[inline]
    #[verified_engine::verified]
    pub fn ct_swap(a: &mut Self, b: &mut Self, choice: u64) {
        debug_assert!(LIMBS > 0, "ct_swap requires positive limb count");
        MontgomeryLimbs::ct_swap(&mut a.x, &mut b.x, choice);
        MontgomeryLimbs::ct_swap(&mut a.y, &mut b.y, choice);
        MontgomeryLimbs::ct_swap(&mut a.z, &mut b.z, choice);
        debug_assert!(a.x.limbs.len() == LIMBS, "limb count invariant");
    }

    /// Converts a finite Jacobian point back to canonical affine coordinates `(x, y)`.
    ///
    /// Returns `None` for the point at infinity $\mathcal{O}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn to_affine(
        &self,
        ctx: &MontgomeryContext<LIMBS>,
    ) -> Option<([u64; LIMBS], [u64; LIMBS])> {
        let z_inv = ctx.ct_inverse(self.z)?;
        let z_inv2 = ctx.square(z_inv);
        let z_inv3 = ctx.mul(z_inv2, z_inv);
        let ax = ctx.from_montgomery(ctx.mul(self.x, z_inv2));
        let ay = ctx.from_montgomery(ctx.mul(self.y, z_inv3));
        debug_assert!(
            ax.len() == LIMBS && ay.len() == LIMBS,
            "affine limb lengths"
        );
        Some((ax, ay))
    }
}

/// Short-Weierstrass curve $E(\mathbb{F}_p): y^2 \equiv x^3 + ax + b \pmod p$ over multi-limb primes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantTimeWeierstrassCurve<const LIMBS: usize> {
    ctx: MontgomeryContext<LIMBS>,
    a: MontgomeryLimbs<LIMBS>,
    b: MontgomeryLimbs<LIMBS>,
}

impl<const LIMBS: usize> ConstantTimeWeierstrassCurve<LIMBS> {
    /// Constructs a constant-time curve from a validated [`MontgomeryContext`] and `(a, b)` limbs.
    ///
    /// # Errors
    /// Returns [`EllipticCurveError::SingularRealCurve`] when the discriminant $4a^3 + 27b^2 \equiv 0 \pmod p$.
    #[verified_engine::verified]
    pub fn new(
        ctx: MontgomeryContext<LIMBS>,
        a_raw: [u64; LIMBS],
        b_raw: [u64; LIMBS],
    ) -> Result<Self, EllipticCurveError> {
        let a = ctx.to_montgomery(a_raw);
        let b = ctx.to_montgomery(b_raw);
        let a2 = ctx.square(a);
        let a3 = ctx.mul(a2, a);
        let b2 = ctx.square(b);
        let mut four = [0_u64; LIMBS];
        four[0] = 4;
        let mut twenty_seven = [0_u64; LIMBS];
        twenty_seven[0] = 27;
        let disc = ctx.add(
            ctx.mul(ctx.to_montgomery(four), a3),
            ctx.mul(ctx.to_montgomery(twenty_seven), b2),
        );
        if disc.ct_is_zero() == 1 {
            return Err(EllipticCurveError::SingularRealCurve);
        }
        debug_assert!(disc.ct_is_zero() == 0, "curve must be non-singular");
        Ok(Self { ctx, a, b })
    }

    /// Returns the underlying Montgomery prime-field context.
    #[inline]
    #[must_use]
    pub const fn context(&self) -> &MontgomeryContext<LIMBS> {
        &self.ctx
    }

    /// Checks whether a Jacobian point lies on $E(\mathbb{F}_p)$ (including $\mathcal{O}$).
    #[must_use]
    #[verified_engine::verified]
    pub fn is_on_curve(&self, p: &ProjectivePoint<LIMBS>) -> bool {
        let inf = p.ct_is_infinity();
        let y2 = self.ctx.square(p.y);
        let x2 = self.ctx.square(p.x);
        let x3 = self.ctx.mul(x2, p.x);
        let z2 = self.ctx.square(p.z);
        let z4 = self.ctx.square(z2);
        let z6 = self.ctx.mul(z4, z2);
        let axz4 = self.ctx.mul(self.ctx.mul(self.a, p.x), z4);
        let bz6 = self.ctx.mul(self.b, z6);
        let rhs = self.ctx.add(self.ctx.add(x3, axz4), bz6);
        let eq = y2.ct_eq(&rhs);
        debug_assert!(inf <= 1 && eq <= 1, "boolean flags");
        (inf | eq) == 1
    }

    /// Constant-time Jacobian point doubling $2P$ (handling $P = \mathcal{O}$ and $Y = 0$).
    #[must_use]
    #[verified_engine::verified]
    pub fn double(&self, p: &ProjectivePoint<LIMBS>) -> ProjectivePoint<LIMBS> {
        let c = &self.ctx;
        let xx = c.square(p.x);
        let yy = c.square(p.y);
        let yyyy = c.square(yy);
        let zz = c.square(p.z);
        let zzzz = c.square(zz);
        let x_plus_yy = c.add(p.x, yy);
        let s2 = c.sub(c.sub(c.square(x_plus_yy), xx), yyyy);
        let s = c.add(s2, s2);
        let m = c.add(c.add(c.add(xx, xx), xx), c.mul(self.a, zzzz));
        let x3 = c.sub(c.square(m), c.add(s, s));
        let y8 = c.add(yyyy, yyyy);
        let y8 = c.add(y8, y8);
        let y8 = c.add(y8, y8);
        let y3 = c.sub(c.mul(m, c.sub(s, x3)), y8);
        let z3 = c.sub(c.sub(c.square(c.add(p.y, p.z)), yy), zz);
        let is_inf = p.ct_is_infinity() | p.y.ct_is_zero();
        debug_assert!(is_inf <= 1, "infinity choice must be boolean");
        ProjectivePoint::ct_select(
            ProjectivePoint {
                x: x3,
                y: y3,
                z: z3,
            },
            ProjectivePoint::infinity(c),
            is_inf,
        )
    }

    /// Constant-time complete Jacobian point addition $P + Q$.
    #[must_use]
    #[verified_engine::verified]
    pub fn add(
        &self,
        p: &ProjectivePoint<LIMBS>,
        q: &ProjectivePoint<LIMBS>,
    ) -> ProjectivePoint<LIMBS> {
        let c = &self.ctx;
        let z1z1 = c.square(p.z);
        let z2z2 = c.square(q.z);
        let u1 = c.mul(p.x, z2z2);
        let u2 = c.mul(q.x, z1z1);
        let s1 = c.mul(p.y, c.mul(q.z, z2z2));
        let s2 = c.mul(q.y, c.mul(p.z, z1z1));
        let h = c.sub(u2, u1);
        let r = c.sub(s2, s1);
        let hh = c.square(h);
        let hhh = c.mul(h, hh);
        let v = c.mul(u1, hh);
        let x3 = c.sub(c.sub(c.square(r), hhh), c.add(v, v));
        let y3 = c.sub(c.mul(r, c.sub(v, x3)), c.mul(s1, hhh));
        let z3 = c.mul(c.mul(p.z, q.z), h);
        let general = ProjectivePoint {
            x: x3,
            y: y3,
            z: z3,
        };
        let doubled = self.double(p);
        let inf = ProjectivePoint::infinity(c);
        let h_zero = h.ct_is_zero();
        let r_zero = r.ct_is_zero();
        let same_x_res = ProjectivePoint::ct_select(inf, doubled, r_zero);
        let res = ProjectivePoint::ct_select(general, same_x_res, h_zero);
        let res = ProjectivePoint::ct_select(res, *q, p.ct_is_infinity());
        debug_assert!(h_zero <= 1 && r_zero <= 1, "flags must be boolean");
        ProjectivePoint::ct_select(res, *p, q.ct_is_infinity())
    }

    /// Constant-time Montgomery ladder scalar multiplication $\[k\]P$.
    ///
    /// Executes exactly `LIMBS * 64` ladder steps with branch-free conditional swaps.
    #[must_use]
    #[verified_engine::verified]
    pub fn scalar_mul(
        &self,
        p: &ProjectivePoint<LIMBS>,
        scalar: &[u64; LIMBS],
    ) -> ProjectivePoint<LIMBS> {
        debug_assert!(LIMBS > 0, "scalar_mul requires positive limb count");
        let mut r0 = ProjectivePoint::infinity(&self.ctx);
        let mut r1 = *p;
        let mut limb_idx = LIMBS;
        while limb_idx > 0 {
            limb_idx -= 1;
            let word = scalar[limb_idx];
            let mut bit = 64_u32;
            while bit > 0 {
                bit -= 1;
                let flag = (word >> bit) & 1;
                ProjectivePoint::ct_swap(&mut r0, &mut r1, flag);
                r1 = self.add(&r0, &r1);
                r0 = self.double(&r0);
                ProjectivePoint::ct_swap(&mut r0, &mut r1, flag);
            }
        }
        debug_assert!(limb_idx == 0, "all scalar limbs must be processed");
        r0
    }
}
