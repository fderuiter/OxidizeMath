# Mathematical Specification: `domain_actuarial`

## 1. Life Contingencies, Mortality Laws & Thiele Reserves

### Gompertz-Makeham Mortality Law
For issue age $x \ge 0$ and parameters $A \ge 0, B > 0, c > 1$:
$$\mu_x = A + B c^x, \qquad {}_t p_x = \exp\!\left(-A t - \frac{B c^x (c^t - 1)}{\ln c}\right)$$
References: Makeham (1860), *On the Law of Mortality*, J. Inst. Actuaries; Dickson, Hardy & Waters (2020), *Actuarial Mathematics for Life Contingent Risks*, DOI: `10.1017/9781108784184`.

### Lee-Carter Mortality Model
Log-central death rates $\ln m_{x,t} = a_x + b_x \kappa_t + \varepsilon_{x,t}$ are fitted via rank-1 singular value decomposition with identifiability constraints $\sum_x b_x = 1$ and $\sum_t \kappa_t = 0$.
Reference: Lee & Carter (1992), *Modeling and Forecasting U.S. Mortality*, JASA 87(419), DOI: `10.1080/01621459.1992.10475265`.

### Discrete Life Tables & Thiele's Differential Equation
For annual effective interest rate $i > -1$, discount factor $v = (1+i)^{-1}$, and force of interest $\delta = \ln(1+i)$:
$$A_x = \sum_{k=0}^{\omega - x - 1} v^{k+1} \, {}_k p_x \, q_{x+k}, \qquad \ddot{a}_x = \sum_{k=0}^{\omega - x - 1} v^k \, {}_k p_x, \qquad {}_t V_x = 1 - \frac{\ddot{a}_{x+t}}{\ddot{a}_x}$$
Continuous policy reserves satisfy Thiele's ODE:
$$\frac{d V_t}{dt} = \delta V_t + \bar{P} - \mu_{x+t}(B - V_t), \qquad V_0 = 0$$
integrated via classical 4th-order Runge-Kutta (`RK4`) over caller-owned scratch slices.

### Greenwood Survival Variance
For Kaplan-Meier survival estimate $\hat{S}(t) = \prod_{t_i \le t}(1 - d_i / n_i)$:
$$\widehat{\mathrm{Var}}(\hat{S}(t)) = \hat{S}(t)^2 \sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)}$$
Reference: Greenwood (1926), *The Natural Duration of Cancer*, Reports on Public Health and Medical Subjects No. 33.

## 2. Collective Risk, Panjer Recursion & Pollaczek-Khinchine Ruin

### Panjer $(a, b, 0)$ Recursion
For claim count distribution $p_k = (a + b/k) p_{k-1}$ and discretized severity $f_j$:
$$g_0 = P_N(f_0), \qquad g_k = \frac{1}{1 - a f_0} \sum_{j=1}^k \left(a + \frac{b j}{k}\right) f_j g_{k-j}$$
Reference: Panjer (1981), *Recursive Evaluation of a Family of Compound Distributions*, ASTIN Bulletin 12(1), DOI: `10.1017/S0515036100006796`.

### Pollaczek-Khinchine Ruin Formula
Under compound Poisson surplus with relative security loading $\theta > 0$ and claim severity $F(x)$ with mean $\mu$, the equilibrium distribution is $F_e(x) = \mu^{-1} \int_0^x (1 - F(y))\,dy$, and ultimate ruin probability $\psi(u)$ is the tail of a compound geometric distribution with parameter $q = (1+\theta)^{-1}$:
$$\psi(u) = \frac{1}{1+\theta} \sum_{n=1}^{\infty} \left(\frac{1}{1+\theta}\right)^{n-1} \left(1 - F_e^{*n}(u)\right)$$
Reference: Embrechts, Klüppelberg & Mikosch (1997), *Modelling Extremal Events for Insurance and Finance*, DOI: `10.1007/978-3-642-33483-2`.

## 3. Loss Reserving & Empirical Bayes Credibility

### Mack (1993) Distribution-Free Chain-Ladder
Age-to-age factors $\hat{f}_j = \frac{\sum_{i=0}^{n-j-2} C_{i,j+1}}{\sum_{i=0}^{n-j-2} C_{i,j}}$ and variance parameters $\hat{\sigma}_j^2 = \frac{1}{n-j-2} \sum_{i=0}^{n-j-2} C_{i,j} (C_{i,j+1}/C_{i,j} - \hat{f}_j)^2$ yield distribution-free `IBNR` reserves and mean squared prediction errors.
Reference: Mack (1993), *Distribution-free Calculation of the Standard Error of Chain Ladder Reserve Estimates*, ASTIN Bulletin 23(2), DOI: `10.2143/AST.23.2.2005092`.

### Bornhuetter-Ferguson & Bühlmann-Straub Credibility
Bornhuetter-Ferguson projects unpaid losses as $\mathrm{IBNR}_i^{\mathrm{BF}} = E_i (1 - \mathrm{CDF}_i^{-1})$.
Bühlmann-Straub shrinks noisy cell means $\bar{X}_i$ toward collective mean $\hat{\mu}$ via $Z_i = w_i / (w_i + k)$ where $k = \hat{v}/\hat{a}$.
Reference: Bühlmann & Straub (1970), *Glaubwürdigkeit für Schadensätze*, Mitteilungen der Vereinigung Schweizerischer Versicherungsmathematiker 70, 111–133.

## 4. Extreme Value Theory & Tail-Dependent Copulas

### GEV and GPD Peaks-Over-Threshold (POT)
By the Pickands-Balkema-de Haan theorem, exceedances $Y = X - u \mid X > u$ converge to the Generalized Pareto Distribution $G_{\xi, \sigma}(y) = 1 - (1 + \xi y / \sigma)^{-1/\xi}$. High-quantile Value-at-Risk and Tail Value-at-Risk are:
$$\mathrm{VaR}_p = u + \frac{\sigma}{\xi}\left[\left(\frac{1-p}{\zeta_u}\right)^{-\xi} - 1\right], \qquad \mathrm{TVaR}_p = \frac{\mathrm{VaR}_p + \sigma - \xi u}{1 - \xi}$$
References: Pickands (1975), DOI: `10.1214/aos/1176343003`; Balkema & de Haan (1974), DOI: `10.1214/aop/1176996548`.

### Tail-Dependent Copulas
- **Clayton** ($\theta > 0$): $C_\theta(\mathbf{u}) = \left(\sum_{j=1}^d u_j^{-\theta} - d + 1\right)^{-1/\theta}$, lower tail dependence $\lambda_L = 2^{-1/\theta}$.
- **Gumbel** ($\theta \ge 1$): $C_\theta(\mathbf{u}) = \exp\!\left(-\left[\sum_{j=1}^d (-\ln u_j)^\theta\right]^{1/\theta}\right)$, upper tail dependence $\lambda_U = 2 - 2^{1/\theta}$.
- **Student-$t_\nu$** ($\nu > 0$): elliptical copula with symmetric tail dependence $\lambda_L = \lambda_U = 2 t_{\nu+1}\!\left(-\sqrt{(\nu+1)(1-\rho)/(1+\rho)}\right)$.
Reference: Nelsen (2006), *An Introduction to Copulas*, DOI: `10.1007/0-387-28678-0`.
