# PDE and Numerical Scheme for the Uniswap V4 Hook Model

This note describes the value-function PDE and finite-difference method
implemented by the four pool variants in this folder:

- [`Uniswap V4 Hook Model USDC-WETH-USD.ipynb`](./Uniswap%20V4%20Hook%20Model%20USDC-WETH-USD.ipynb)
- [`Uniswap V4 Hook Model USDC-WETH-ETH.ipynb`](./Uniswap%20V4%20Hook%20Model%20USDC-WETH-ETH.ipynb)
- [`Uniswap V4 Hook Model WBTC-USDC-USD.ipynb`](./Uniswap%20V4%20Hook%20Model%20WBTC-USDC-USD.ipynb)
- [`Uniswap V4 Hook Model WBTC-WETH-ETH.ipynb`](./Uniswap%20V4%20Hook%20Model%20WBTC-WETH-ETH.ipynb)

The model uses one state variable $s$, scaled staked wealth, and value
function $V(t,s)$. Each notebook uses the same $\alpha$-sensitivity solver
and replaces the pool-specific volatility, drift, cost, unit scaling, and
stake bounds.

## PDE

The notebook solves the controlled Hamilton-Jacobi-Bellman equation

$$
0 = V_t + \frac{\sigma^2s^2}{8}V_{ss} + b_0(s)V_s + c_0(s)V + H_\omega + H_\nu,
$$

for $0<t<T$ and $0<s<s_{\max}$, with terminal condition

$$
V(T,s)=-e^{-\gamma s}.
$$

The uncontrolled drift and reaction coefficients are

$$
b_0(s)=-\left[\frac{\sigma^2}{8(1-\alpha^{-1/2})} + \frac{(1-\lambda)\kappa}{E_\tau}\right]s,
\qquad
c_0(s)=-\gamma\left[\frac{\bar a}{1-\alpha^{-1/2}}s-\frac{c_{r,\mathrm{loc}}}{E_\tau}\right].
$$

The deposit and withdrawal controls are independently optimized over bounded rates:

$$
H_\omega=\max_{0\leq\omega\leq\bar\omega}\omega\left[\lambda V_s+\gamma(1+\ell_\omega)V\right],
\qquad
H_\nu=\max_{0\leq\nu\leq\bar\nu}\nu\left[-V_s-\gamma(\lambda-\ell_\nu)V\right].
$$

Here $\bar a$ is the pool-specific base drift parameter and

$$
\begin{aligned}
 d&=\delta\ln\alpha,
 &E_\tau&=\frac{2d}{\sigma^2}\tanh\left(\frac d2\right),\\
 \kappa&=\frac{\alpha^{-(1-\delta)/2}-\alpha^{-(1+\delta)/2}}
 {2\left(2-\alpha^{-(1-\delta)/2}-\alpha^{-(1+\delta)/2}\right)},\\
 c_{\mathrm{cost,loc}}&=\frac{c_{\mathrm{cost,true}}}{\mathrm{scaling}},
 &c_{r,\mathrm{loc}}&=\frac{c_{r,\mathrm{true}}}{\mathrm{scaling}},\\
 \ell_\omega&=\frac{c_{\mathrm{cost,loc}}}{\bar\omega},
 &\ell_\nu&=\frac{c_{\mathrm{cost,loc}}}{\bar\nu}.
\end{aligned}
$$

The full drift and reaction terms in the discretization are $B=b_0(s)+\lambda\omega-\nu$ and $C=c_0(s)+\gamma(1+\ell_\omega)\omega-\gamma(\lambda-\ell_\nu)\nu$.

The notebooks scale physical quantities by $M=$ `scaling_factor`:
$s_{\max}=s_{\max}^{\mathrm{true}}/M$,
$\bar\omega=\bar\omega^{\mathrm{true}}/M$,
$\bar\nu=\bar\nu^{\mathrm{true}}/M$,
$c_{\mathrm{cost,loc}}=c_{\mathrm{cost,true}}/M$,
$c_{r,\mathrm{loc}}=c_{r,\mathrm{true}}/M$, and
$\gamma=\gamma_{\mathrm{true}}M$. All four variants use $I=1500$, $T=3$,
$\lambda=0.997$, $\delta=0.5$, $M=15$ for USD units and $M=6000$ for ETH
units, and six values of $\alpha$ for the sensitivity sweep.

## Numerical method

**Grid and terminal data:** The solver uses a uniform spatial grid $s_i=i\Delta s$ on $[0,s_{\max}]$ and a uniform time grid. It initializes the terminal time column with $V_i^N=-e^{-\gamma s_i}$ and marches backward in time.

**Control optimization:** At each step it estimates the spatial derivative using the forward difference

$$
D_sV_i^{n+1}=\frac{V_{i+1}^{n+1}-V_i^{n+1}}{\Delta s}.
$$

Each bounded control is bang-bang: it is set to its maximum rate when its
switching expression is positive and to zero otherwise. The deposit switch
is $\lambda D_sV_i^{n+1}+\gamma(1+\ell_\omega)V_i^{n+1}$ for $i<I$. The
withdrawal switch is
$-D_sV_i^{n+1}-\gamma(\lambda-\ell_\nu)V_{i+1}^{n+1}$ for the interval
$i=1,\ldots,I$. The boundary controls are $\nu=0$ at $s=0$ and $\omega=0$
at $s=s_{\max}$.

**Spatial operator and update:** The diffusion coefficient is $A_i=\sigma^2s_i^2/8$. The drift is split into $B_i^+=\max(B_i,0)$ and $B_i^- =\max(-B_i,0)$ for upwinding. The explicit update weights are

$$
\begin{aligned}
p_{\mathrm{up},i}&=\frac{\Delta t A_i}{\Delta s^2}+\frac{\Delta t B_i^+}{\Delta s},\\
p_{\mathrm{down},i}&=\frac{\Delta t A_i}{\Delta s^2}+\frac{\Delta t B_i^-}{\Delta s},\\
p_{\mathrm{center},i}&=1-\frac{2\Delta t A_i}{\Delta s^2}
-\frac{\Delta t(B_i^++B_i^-)}{\Delta s}+\Delta t C_i,
\end{aligned}
$$

and interior values are updated by

$$
V_i^n=p_{\mathrm{up},i}V_{i+1}^{n+1}+p_{\mathrm{down},i}V_{i-1}^{n+1}+p_{\mathrm{center},i}V_i^{n+1}.
$$

At $s=0$, the lower-boundary update omits the lower ghost node and uses only
the upward and center weights. At $s=s_{\max}$, the solver uses
$V_{I+1}^{n+1}=(V_I^{n+1})^2/V_{I-1}^{n+1}$ as an extrapolated upper ghost
value, equivalent to zero second difference of $\ln(-V)$.

**Time-step selection and scheme:** For each $\alpha$ value, the notebook
estimates a maximum rate over the no-control, maximum-deposit, and
maximum-withdrawal cases:

$$
R=\frac{2A}{\Delta s^2}
+\frac{|B|}{\Delta s}
+\max(-C,0).
$$

It sets $\Delta t_{\max}=1/R_{\max}$ over all grid points and candidate
actions, chooses $N=\lceil T/\Delta t_{\max}\rceil$, and uses
$\Delta t=T/N$. The resulting scheme is explicit and first-order in time,
uses central diffusion coefficients and upwind drift, and marches backward
from maturity. The notebooks save 10,001 target-time indices on a uniform
$[0,T]$ grid, then select the nearest internal step for each target,
including repeated indices if a shorter internal step budget requires it.
