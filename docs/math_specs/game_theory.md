# Canonical Mathematical Specification: `game_theory`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`domain_economics::economics::game_theory`](../../crates/03_domains/domain_economics/README.md).

## 1. Mechanism Design & Myerson Optimal Auctions

### Governing Equations

For bidder valuation distribution $F(v)$ with density $f(v)$, Myerson's virtual valuation is:
$$J(v) = v - \frac{1 - F(v)}{f(v)}$$
with $J(v) = -\infty$ when $f(v) \to 0$ in the lower tail ($F(v) < 1$). For irregular distributions, the ironed virtual valuation $\bar{J}(v) = -\bar{R}'(F(v))$ is derived from the upper concave hull $\bar{R}(q)$ of the quantile revenue curve $R(q) = (1 - q) F^{-1}(q)$. Multi-item `VCG` assigns the welfare-maximizing allocation $a^* \in \arg\max_a \sum_i v_i(a)$ with Clarke pivot payments $p_i = W_{-i} - \sum_{j \ne i} v_j(a^*)$.

### Citations

- Myerson, R. B. (1981), *Optimal Auction Design*, *Mathematics of Operations Research* 6(1), 58–73, DOI: `10.1287/moor.6.1.58`.
- Vickrey, W. (1961), *Counterspeculation, Auctions, and Competitive Sealed Tenders*, *Journal of Finance* 16(1), 8–37.
- Clarke, E. H. (1971), *Multipart Pricing of Public Goods*, *Public Choice* 11, 17–33.

### Stability

Lower-tail vanishing density returns `f64::NEG_INFINITY` to prevent false positive-root reserve collapse on `Beta(4, 4)` through `Beta(8, 8)`. Concave-hull ironing guarantees non-decreasing $\bar{J}(v)$.

### Domain of Validity

Requires valid continuous valuation distributions with finite support or integrable tails, and non-negative finite bundle valuations with $m \le 12$ items for exact combinatorial `VCG`.

## 2. Equilibrium, Evolutionary Dynamics, and Mean-Field Games

### Governing Equations

Replicator dynamics $\dot{x}_i = x_i ((Ax)_i - x^T A x)$ on the probability simplex, Kakutani/Nash equilibrium existence, and coupled Hamilton-Jacobi-Bellman / Fokker-Planck mean-field game systems.

### Citations

- Nash, J. (1951), *Non-Cooperative Games*, *Annals of Mathematics* 54(2), 286–295.
- Lasry, J.-M. & Lions, P.-L. (2007), *Mean Field Games*, *Japanese Journal of Mathematics* 2, 229–260.

### Stability

Simplex projection and monotone HJB/Fokker-Planck discretizations preserve non-negativity and unit probability mass.

### Domain of Validity

Requires square finite payoff matrices, valid simplex initial states, and positive grid steps.
