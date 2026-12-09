# Canonical Mathematical Specification: `domain_cs`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_cs`](../../crates/03_domains/domain_cs/README.md) (`oxidizemath::cs`), linked to peer-reviewed geometry, computer vision, DSP, streaming, distributed systems, cryptography, coding theory, and formal verification literature.

## 1. Computational Geometry & Isosurface Extraction (`cs::geometry`)

- **Governing Equation**: Level-set surface $S_c = \{\mathbf{x} \in \mathbb{R}^3 : f(\mathbf{x}) = c\}$ extracted via trilinear edge interpolation $\mathbf{p} = \mathbf{p}_a + \frac{c - f_a}{f_b - f_a}(\mathbf{p}_b - \mathbf{p}_a)$ over Marching Cubes LUTs, with cutting-plane cap closure and outward-oriented manifold winding.
- **Substrate**: `oxidize_core::mesh::FlatBvh` (iterative SAH bounding-volume hierarchy over `OwnedByteArena` SoA regions) for $O(\log N)$ nearest-point queries.
- **References**: Lorensen & Cline (1987), DOI `10.1145/37401.37422`; Wald (2007), DOI `10.1109/RT.2007.4342588`.
- **Stability & Domain of Validity**: Rejects non-finite spacings/isovalues and grids smaller than $2 \times 2 \times 2$; `extract_*_into` runs with zero heap allocations after workspace warmup.

## 2. 3D Registration & Multi-View Computer Vision (`cs::vision`)

- **Kabsch-Umeyama**: Minimizes $\sum_i \| s R \mathbf{p}_i + \mathbf{t} - \mathbf{q}_i \|_2^2$ via $3 \times 3$ Jacobi SVD of the cross-covariance matrix $\Sigma = U D V^T$, setting $R = U \operatorname{diag}(1, 1, \det(UV^T)) V^T \in SO(3)$ (Umeyama 1991, DOI `10.1109/34.88573`).
- **Point-to-Plane ICP**: Minimizes $\sum_i ((\mathbf{R}\mathbf{p}_i + \mathbf{t} - \mathbf{q}_i) \cdot \mathbf{n}_i)^2$ via damped $6 \times 6$ linearized Gauss-Newton updates mapped onto $SO(3)$ with exact Rodrigues exponentials and `FlatBvh` nearest-neighbor lookups (Chen & Medioni 1992).
- **Pinhole Calibration, Homography, Epipolar & Triangulation**: Normalized DLT ($2N \times 12$ / $2N \times 9$ / $N \times 9$ SVD via `engine_linalg::svd_jacobi`), RQ decomposition into $K[R \mid \mathbf{t}]$, deterministic `OxidizeRng` RANSAC homography, rank-2 enforced 8-point fundamental matrix $F$ (Hartley 1997, DOI `10.1109/34.601246`), essential decomposition $E = K_2^T F K_1$, and 4-row linear DLT triangulation (Hartley & Zisserman 2004).

## 3. Digital Signal Processing (`cs::dsp`)

- **STFT / COLA ISTFT & MFCC**: Arena-backed `engine_spectral` STFT/IRFFT with periodic Hann/Hamming/Blackman-Harris/Kaiser windows and squared-window overlap-add normalization $\hat{x}[t] = \frac{\sum_m w_{t-mH} \operatorname{IRFFT}(S_m)[t-mH]}{\sum_m w_{t-mH}^2}$ (Griffin & Lim 1984, DOI `10.1109/TASSP.1984.1164317`), followed by triangular Mel filterbanks and Type-II DCT.
- **Audio EQ Cookbook Biquads & Butterworth IIR**: Bilinear-transform direct-form-II transposed biquads (`lowpass`, `highpass`, `bandpass`, `notch`, `peaking_eq`, `low_shelf`, `high_shelf`) and cascaded $N$-th order Butterworth sections (Bristow-Johnson 2005).
- **Windowed-Sinc FIR & Levinson-Durbin LPC**: Linear-phase windowed-sinc FIR convolution and $O(p^2)$ Levinson-Durbin recursion with Schur-Cohn stability check $|k_m| < 1$ (Makhoul 1975, DOI `10.1109/PROC.1975.9792`).

## 4. Sublinear Streaming Sketches (`cs::streaming`)

- **HyperLogLog**: Harmonic-mean cardinality estimator over $m = 2^p$ registers backed by `OwnedByteArena` with small-range LinearCounting and large-range corrections, relative standard error $\approx 1.04/\sqrt{m}$ (Flajolet et al. 2007).
- **Count-Min Sketch**: $d \times w$ conservative point-frequency estimator with additive error $\le \varepsilon \|\mathbf{a}\|_1$ with probability $\ge 1 - \delta$ (Cormode & Muthukrishnan 2005, DOI `10.1016/j.jalgor.2003.12.001`).
- **Bloom & Static XorFilter**: Double-hashed bitset `BloomFilter` and 3-wise peeling `XorFilter` (~1.23 bytes/key, zero false negatives; Graf & Lemire 2020, DOI `10.1145/3376122`).
- **t-digest & KLL Sketch**: Scale-function $k_1(q) = \frac{\delta}{2\pi}\arcsin(2q - 1)$ centroid clustering (`TDigest`, Dunning & Ertl 2019) and deterministic compactor hierarchy (`KllSketch`, Karnin, Lang & Liberty 2016).

## 5. Distributed Systems & Queueing Networks (`cs::systems`)

- **Open & Closed Jackson Networks**: Open traffic equations $(I - P^T)\boldsymbol{\lambda} = \boldsymbol{\gamma}$ solved via `engine_linalg` partial-pivoting LU in `CsScratch`, rejecting $\rho_i \ge 1$; closed single-server networks solved via exact $O(KN)$ Mean Value Analysis (Jackson 1957; Reiser & Lavenberg 1980, DOI `10.1145/322186.322195`). Re-exports Tier-1 `ErlangBTrunk`, `Mg1Queue`, and `MmcQueue`.
- **Vector Clocks & Quorum Systems**: Fixed-capacity `VectorClock<const N: usize>` partial-order comparison (Mattern 1989) and 64-bit bitmask `QuorumSystem` intersection, minimality, Gifford $R + W > N \land 2W > N$ checks, and exact availability evaluation.

## 6. Post-Quantum & Elliptic-Curve Cryptography (`cs::cryptography`)

### Governing Equations

Module-LWE key encapsulation (`ML-KEM-512/768/1024`) operates over the cyclotomic ring $R_q = \mathbb{Z}_q[X]/(X^{256}+1)$ with $q = 3329$; Module-LWE/SIS digital signatures (`ML-DSA-44/65/87`) operate over $q = 8{,}380{,}417$ with rejection sampling on $\|\mathbf{z}\|_\infty < \gamma_1 - \beta$; constant-time 256-bit `ECDSA` (P-256) and `EdDSA` (Ed25519) evaluate projective scalar ladders over prime-order curves; and bilinear Tate pairings over $\mathbb{F}_{p^2}$ evaluate Miller's algorithm followed by final exponentiation:

$$
\mathbf{t} = \mathbf{A}\mathbf{s} + \mathbf{e} \in R_q^k, \qquad
\mathbf{w}_1 = \operatorname{HighBits}(\mathbf{A}\mathbf{z} - c\mathbf{t}_1 2^d), \qquad
e(P, Q) = f_{r,P}(Q)^{(p^2 - 1)/r} \in \mathbb{F}_{p^2}^\times
$$

### Citations

- NIST FIPS 203 (2024), *Module-Lattice-Based Key-Encapsulation Mechanism Standard*, DOI: `10.6028/NIST.FIPS.203`.
- NIST FIPS 204 (2024), *Module-Lattice-Based Digital Signature Standard*, DOI: `10.6028/NIST.FIPS.204`.
- NIST FIPS 186-5 (2023), *Digital Signature Standard (DSS)*, DOI: `10.6028/NIST.FIPS.186-5`.
- Bernstein, D. J. et al. (2012), *High-Speed High-Security Signatures*, *J. Cryptographic Engineering* 2(2), 77–89, DOI: `10.1007/s13389-012-0027-1`.
- Miller, V. S. (2004), *The Weil Pairing, and Its Efficient Calculation*, *J. Cryptology* 17(4), 235–261, DOI: `10.1007/s00145-004-0315-8`.

### Stability

All polynomial NTT butterflies, multi-limb Montgomery reductions, and projective curve ladders execute in constant time with zero secret-dependent branches and zero heap allocations inside `CsScratch`. Rejection sampling in `ML-DSA` and `ECDSA` enforces bounded retry loops and returns typed `CryptoError` variants on buffer or domain mismatches.

### Domain of Validity

Requires exact FIPS-specified key/ciphertext/signature buffer lengths for `ML-KEM` and `ML-DSA`, non-zero scalars $1 \le d < n$ for `ECDSA`, valid curve points on $E(\mathbb{F}_p)$ for `ECDSA`/`EdDSA`, and distinct torsion points $P \in E(\mathbb{F}_p)[r]$ with $Q \in E(\mathbb{F}_{p^2})$ for Tate pairings.

```rust
use oxidizemath::cs::CsScratch;
use oxidizemath::cs::cryptography::{
    MlKemVariant, ml_kem_decaps_in_place, ml_kem_encaps_derand_in_place,
    ml_kem_keygen_derand_in_place,
};

let variant = MlKemVariant::MlKem512;
let sizes = variant.sizes();
let mut scratch = CsScratch::with_capacity(64 * 1024);
let mut ek = vec![0u8; sizes.ek_bytes];
let mut dk = vec![0u8; sizes.dk_bytes];
let mut ct = vec![0u8; sizes.ct_bytes];
let mut ss_enc = [0u8; 32];
let mut ss_dec = [0u8; 32];
ml_kem_keygen_derand_in_place(variant, &[0x11; 32], &[0x22; 32], &mut ek, &mut dk, &mut scratch)
    .unwrap();
ml_kem_encaps_derand_in_place(variant, &ek, &[0x33; 32], &mut ct, &mut ss_enc, &mut scratch)
    .unwrap();
ml_kem_decaps_in_place(variant, &dk, &ct, &mut ss_dec, &mut scratch).unwrap();
assert_eq!(ss_enc, ss_dec);
```

## 7. Channel Error-Correction & Entropy Coding (`cs::coding`)

### Governing Equations

IEEE 802.3 `CRC-32` computes polynomial remainder modulo $G(x)$; extended Hamming $(8,4)$ `SECDED` corrects 1-bit errors and detects 2-bit errors via parity-check matrix $H$; systematic `GF(2^8)` Reed-Solomon decodes up to $t = \lfloor (n - k)/2 \rfloor$ symbol errors via Berlekamp-Massey, Chien search, and Forney magnitudes; binary `LDPC` runs attenuated min-sum belief propagation; Arıkan `Polar` codes apply $G_N = F^{\otimes n}$ with successive-cancellation decoding; and Duda `rANS`/`tANS` encode symbol $s$ with frequency $f_s$ and cumulative count $c_s$ over precision $M = 2^b$:

$$
C(x) = x^{32} M(x) \bmod G(x), \qquad
S_j = \sum_{i=0}^{n-1} r_i \alpha^{i(j+1)}, \qquad
x' = \left\lfloor \frac{x}{f_s} \right\rfloor M + c_s + (x \bmod f_s)
$$

### Citations

- Reed, I. S. & Solomon, G. (1960), *Polynomial Codes over Certain Finite Fields*, *J. Soc. Ind. Appl. Math.* 8(2), 300–304, DOI: `10.1137/0108018`.
- Gallager, R. G. (1962), *Low-Density Parity-Check Codes*, *IRE Trans. Inf. Theory* 8(1), 21–28, DOI: `10.1109/TIT.1962.1057683`.
- Arıkan, E. (2009), *Channel Polarization: A Method for Constructing Capacity-Achieving Codes for Symmetric Binary-Input Memoryless Channels*, *IEEE Trans. Inf. Theory* 55(7), 3051–3073, DOI: `10.1109/TIT.2009.2021379`.
- Duda, J. (2013), *Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding*, arXiv:1311.2540.

### Stability

All finite-field `GF(2^8)` operations use table-free or constant-size exact arithmetic modulo $x^8 + x^4 + x^3 + x^2 + 1$. `LDPC` min-sum clamps log-likelihood ratios to prevent overflow, `Polar` SC uses numerically stable min-sum $f$-updates, and `rANS`/`tANS` enforce strict renormalization invariants with zero heap allocations inside `CsScratch`.

### Domain of Validity

Requires `1 <= n <= 255` and `0 < k < n` for `GF(2^8)` Reed-Solomon, power-of-two block length $N = 2^m$ for Polar codes, normalized positive symbol frequencies summing to $M = 2^b$ for `rANS`/`tANS`, and valid parity-check adjacency bounds for `LDPC`.

```rust
use oxidizemath::cs::CsScratch;
use oxidizemath::cs::coding::{
    crc32_ieee, reed_solomon_decode_in_place, reed_solomon_encode_in_place,
};

assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

let mut scratch = CsScratch::with_capacity(16 * 1024);
let msg = b"OXIDIZEMATH";
let mut codeword = [0u8; 15];
reed_solomon_encode_in_place(msg, 4, &mut codeword, &mut scratch).unwrap();
codeword[2] ^= 0x5A;
codeword[9] ^= 0xA5;
let report = reed_solomon_decode_in_place(&mut codeword, 4, &mut scratch).unwrap();
assert_eq!(report.errors_corrected, 2);
assert_eq!(&codeword[..msg.len()], msg);
```

## 8. Formal Verification (`cs::formal_verification`)

### Governing Equations

Tseitin transformation converts an acyclic Boolean circuit into an equisatisfiable 3-CNF formula; `CDCL` `SAT` performs two-watched-literal Boolean constraint propagation with 1-UIP conflict clause learning; `QF_IDL` difference-logic `SMT` checks feasibility of $x_i - x_j \le c_{ij}$ via negative-cycle detection in the constraint graph combined with lazy `DPLL(T)` theory lemmas; `DFA`/`NFA` routines evaluate transition closures and product emptiness; and `CTL`/`LTL` model checkers compute least/greatest fixpoints over a finite Kripke structure $M = (S, S_0, R, L)$:

$$
x_i - x_j \le c_{ij} \iff \text{no negative cycle in } G_D, \qquad
\llbracket \mathbf{EF}\,\varphi \rrbracket = \mu Z.\,\bigl(\llbracket \varphi \rrbracket \cup \operatorname{Pre}_\exists(Z)\bigr), \qquad
\llbracket \mathbf{AG}\,\varphi \rrbracket = \nu Z.\,\bigl(\llbracket \varphi \rrbracket \cap \operatorname{Pre}_\forall(Z)\bigr)
$$

### Citations

- Tseitin, G. S. (1983), *On the Complexity of Derivation in Propositional Calculus*, *Automation of Reasoning* 2, 466–483, DOI: `10.1007/978-3-642-81955-1_28`.
- Marques-Silva, J. P. & Sakallah, K. A. (1999), *GRASP: A Search Algorithm for Propositional Satisfiability*, *IEEE Trans. Computers* 48(5), 506–521, DOI: `10.1109/12.769433`.
- Nieuwenhuis, R., Oliveras, A. & Tinelli, C. (2006), *Solving SAT and SAT Modulo Theories: From an Abstract Davis-Putnam-Logemann-Loveland Procedure to DPLL(T)*, *J. ACM* 53(6), 937–977, DOI: `10.1145/1217856.1217859`.
- Clarke, E. M., Emerson, E. A. & Sistla, A. P. (1986), *Automatic Verification of Finite-State Concurrent Systems Using Temporal Logic Specifications*, *ACM TOPLAS* 8(2), 244–263, DOI: `10.1145/5397.5399`.

### Stability

All watched-literal trail stacks, `i128` Bellman-Ford distance arrays, NFA epsilon-closure bitsets, and Kripke fixpoint bitvectors are carved from `CsScratch` with deterministic tie-breaking and zero heap allocations. Exact `i128` relaxation and bitwise `!c` negation prevent wraparound in `QF_IDL`, arena-compacted learned clauses preserve trail reason invariants, typed `NfaSymbol` separates $\varepsilon$-moves from `0..=u16::MAX`, and optional RUP / negative-cycle certificates independently verify `Unsat` verdicts.

### Domain of Validity

Requires a validated `CnfView` (`num_vars >= 1`, monotonic CSR offsets, non-zero DIMACS literals within `1..=num_vars`), valid CSR offsets for Kripke transitions, finite state counts with valid initial/accepting indices, and sufficient `CsScratch` arena capacity.

```rust
use oxidizemath::cs::CsScratch;
use oxidizemath::cs::formal_verification::{
    CnfView, SatProofReport, SatStatus, solve_sat_in_place,
};

let mut scratch = CsScratch::with_capacity(16 * 1024);
// (x1 OR x2) AND (NOT x1 OR x2) AND (NOT x2) -> UNSAT
let offsets = [0usize, 2, 4, 5];
let lits = [1i32, 2, -1, 2, -2];
let cnf = CnfView::try_new(2, &lits, &offsets).unwrap();
let mut assignment = [0i8; 2];
let mut proof = SatProofReport::default();
let status =
    solve_sat_in_place(&cnf, 64, &mut assignment, Some(&mut proof), &mut scratch).unwrap();
assert_eq!(status, SatStatus::Unsat);
assert!(proof.unsat_certified);
```
