# PDE and Numerical Method for the Baseline Model

This note describes the value-function solver used by the `*Numba.ipynb`
notebooks in this directory. The notebooks import
[`uniswap_v2_baseline_numba.py`](./uniswap_v2_baseline_numba.py) and call
`run_sensitivity_studies(...)`, which runs `HJB_Single_Simulation(...)` for
the cost and APR sensitivity cases. The solver is a one-dimensional explicit
finite-difference scheme on a uniform grid of scaled stake $S$. The notebooks
also construct a pool-price grid for derived plots; the HJB solver does not
evolve a pool-price or log-state variable.

The solver is shared by the USDC-WETH-USD, USDC-WETH-ETH, WBTC-USDC-USD,
and WBTC-WETH-ETH variants. It uses Numba-compiled CPU code and runs
sensitivity cases concurrently with a thread pool. When `save_data` is
`'Yes'`, each notebook serializes the results and associated parameters to
`ExpU_MCA_Simulation_Result_<parameter_set>.pkl`, then reloads that pickle for
plotting.

## PDE

Let $S$ be scaled staked wealth, $a$ the exogenous asset drift, and
$(\omega,\nu)$ the deposit and withdrawal rates. The controlled state drift
and diffusion coefficient used by the implementation are

$$
b(S,\omega,\nu)=\left(a-\frac{\tilde\sigma^2}{8}\right)S+\lambda\omega-\nu,
\qquad
q(S)=\frac{\hat\sigma^2}{8}S^2+10^{-10}.
$$

Here $q$ is the coefficient multiplying $V_{SS}$ (one half of the
instantaneous variance in the generator). The $10^{-10}$ term is a numerical
floor added to the diffusion coefficient. With $V(t,S)$ denoting the value
function, the interior HJB equation represented by the notebooks is

$$
0=V_t+\max_{(\omega,\nu)\in\mathcal A}\left(
q(S)V_{SS}+b(S,\omega,\nu)V_S+
\gamma\left[\omega-\lambda\nu+c\,\mathbf 1_{\{\omega+\nu>0\}}\right]V
\right),\qquad 0<t<T,\quad 0<S<S_{\max}.
$$

The implemented action set is the fixed three-element set

$$
\mathcal A=\{(0,0),(\omega_{\max},0),(0,\nu_{\max})\}.
$$

Thus the code compares no action, maximum-rate deposit, and maximum-rate
withdrawal; it does not optimize over every intermediate rate or permit
depositing and withdrawing simultaneously. The indicator in the reaction
term applies the transaction-cost adjustment whenever either action is
active. The value is negative exponential utility:

$$
V(T,S)=-\exp(-\gamma S).
$$

The notebooks rescale physical quantities before solving:
$S_{\max}=S_{\max}^{\mathrm{true}}/M$,
$\omega_{\max}=\omega_{\max}^{\mathrm{true}}/M$,
$\nu_{\max}=\nu_{\max}^{\mathrm{true}}/M$,
$c=c^{\mathrm{true}}/M$, and $\gamma=\gamma^{\mathrm{true}}M$, where
$M$ is `scaling_factor`. The PDE and HJB update above use these localized
values. The four variants use $M=15$ for the USD pools, $M=6000$ for the ETH
pools, $T=3$, $\lambda=0.997$, and 1501 grid points. Their pool-specific
volatility, cost, drift, stake bounds, and unit-based maximum rates are
initialized in each notebook.

## Numerical method

**State grid and generator:** The solver uses a uniform grid
$S_j=j\Delta S$ on $[0,S_{\max}]$. For each of the three actions, it evaluates
the drift $b_j$ and diffusion coefficient $q_j$. The drift is split into
positive and negative parts, $b_j^+=\max(b_j,0)$ and
$b_j^-=\max(-b_j,0)$, to form the upwind Markov-chain transition
probabilities

$$
\begin{aligned}
p_{+,j}&=\Delta t\left(\frac{b_j^+}{\Delta S}+\frac{q_j}{\Delta S^2}\right),\\
p_{-,j}&=\Delta t\left(\frac{b_j^-}{\Delta S}+\frac{q_j}{\Delta S^2}\right),\\
p_{0,j}&=1-\Delta t\left(\frac{|b_j|}{\Delta S}+\frac{2q_j}{\Delta S^2}\right).
\end{aligned}
$$

These weights approximate the drift with one-sided upwinding and the second
derivative with a centered difference.

**Backward Bellman update:** For action $m\in\mathcal A$, let
$r_m=\gamma[\omega_m-\lambda\nu_m+c\mathbf 1_{\{\omega_m+\nu_m>0\}}]$
and $\beta_m=\exp(\Delta t\,r_m)$. At each time step, the solver computes

$$
V_j^n=\max_{m\in\mathcal A}\left(\beta_m\left(p_{+,j}^mV_{j+1}^{n+1}+p_{0,j}^mV_j^{n+1}+p_{-,j}^mV_{j-1}^{n+1}\right)\right).
$$

This is an explicit, first-order time discretization of the HJB equation
with the action maximization performed at every node and time level. The
maximizing action index is stored as the policy. The spatial gradient is
computed for saved time slices after the Bellman maximization: centered
differences at interior nodes and one-sided differences at both boundaries.

Only selected time slices of the value, policy, and spatial-gradient arrays
are retained. The notebooks request at most 10,001 saved slices; since the
grid has 1501 points, this means that many coarse save indices are selected
when a solve has enough internal steps.

**Boundaries:** At $S=0$, the lower-going transition probability is folded
into the upper-going probability. In addition, an action is inadmissible if
its drift at the lower boundary is negative; its expected value is excluded
from the maximization. At $S=S_{\max}$, the upper-going probability is folded
into the lower-going probability. These are reflecting/state-constraint
closures applied to the discrete transition stencil, rather than separately
evaluated ghost-node equations.

**Time-step restriction:** At each grid point the operator uses
$b=(a-\tilde\sigma^2/8)S+\lambda\omega-\nu$ and
$q=\hat\sigma^2S^2/8+10^{-10}$. For the spatial stability bound, the code
sets

$$
b_{\max}=|a-\tilde\sigma^2/8|S_{\max}+\lambda\omega_{\max},
\qquad
q_{\max}^{\mathrm{CFL}}=\hat\sigma^2S_{\max}^2/8,
$$

where $q_{\max}^{\mathrm{CFL}}$ does not include the $10^{-10}$ operator
floor. A second bound limits the exponential reaction multiplier:

$$
\Delta t_{\max}=\min\left(\frac{(\Delta S)^2}{b_{\max}\Delta S+2q_{\max}^{\mathrm{CFL}}+10^{-12}},\frac{1-10^{-6}}{\gamma(\omega_{\max}+c)}\right).
$$

The solver takes $N=\lceil T/\Delta t_{\max}\rceil$ steps and uses
$\Delta t=T/N$ for the backward recursion. The returned history is
selectively sampled; the function resets its returned `time_step` and `dt`
to describe the saved-history count and spacing after the recursion, rather
than the internal $N$ and time step used for stability. The internal values
are the ones relevant to the numerical update.
