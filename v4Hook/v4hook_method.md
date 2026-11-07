# PDE and Numerical Scheme for Concentrated Liquidity Hook Model

This note summarizes the value-function PDE and finite-difference method implemented by [`V3 New USD.ipynb`](./V3%20New%20USD.ipynb) in the v4 hook model.

## PDE

The notebook computes a one-state value function $V(t,s)$, where $s$ is the staked-wealth state. Reading the drift, diffusion, reaction, and switching terms from `Uniswap_V3_MCA`, the controlled HJB equation is

$$
0 = V_t + \frac{1}{2}(g^\ast)^2s^2V_{ss} - \frac{\sigma^2s}{4D^\ast}V_s - \gamma\left(\frac{\bar a}{\ln\alpha}s - \frac{\kappa_{\mathrm{loc}}}{\ln^2(\alpha/x^\ast)}\right)V + H_\omega + H_\nu.
$$

The deposit and withdrawal Hamiltonians are

$$
H_\omega = \max_{0\leq\omega\leq\bar\omega} \omega\left[\lambda V_s + \gamma(1+\ell_\omega)V\right].
$$

$$
H_\nu = \max_{0\leq\nu\leq\bar\nu} \nu\left[-V_s - \gamma(\lambda-\ell_\nu)V\right].
$$

The equation holds for $0<t<T$ and $0<s<s_{\max}$, with terminal condition

$$
V(T,s) = -e^{-\gamma s}.
$$

The coefficients and friction terms used by the solver are

$$
\ell_\omega=\frac{c_{\mathrm{loc}}}{\bar\omega},\qquad
\ell_\nu=\frac{c_{\mathrm{loc}}}{\bar\nu},\qquad
c_{\mathrm{loc}}=\frac{c_{\mathrm{cost,true}}}{\text{scaling}},\qquad
\kappa_{\mathrm{loc}}=\frac{\kappa}{\text{scaling}}.
$$

The model computes $x^\ast$, $D^\ast$, and $g^\ast$ from $(\bar a,\alpha,\sigma)$ before the time-stepping loop. It first defines

$$
\xi = \frac{2\bar a}{\sigma\ln\alpha}, \qquad \phi^\ast = \frac{1}{1+\sqrt{1-\alpha+\frac{\alpha\sigma}{2\xi}}}.
$$

The target price-to-center ratio is

$$
x^\ast = \alpha(\phi^\ast)^2.
$$

The normalized capital denominator at that target is

$$
D^\ast = 2-\phi^\ast-\frac{1}{\alpha\phi^\ast}.
$$

The staked-position volatility at that target is

$$
g^\ast = \frac{\sigma(1-\phi^\ast)}{D^\ast}.
$$

The notebook requires $\alpha>1$ and the interior regime $\xi_0<\xi<\xi_1$, with a positive square-root radicand, where

$$
\xi_0 = \frac{\sigma\sqrt{\alpha}}{4(\sqrt{\alpha}-1)}, \qquad \xi_1 = \frac{\sigma\alpha}{2(\alpha-1)}.
$$

The deposit rate $\omega$ and withdrawal rate $\nu$ are bounded controls. Their Hamiltonian terms are separable, so each is maximized independently.

## Numerical scheme

**Grid and terminal data:** Use a uniform spatial grid $s_i=i\Delta s$ and time grid $t_n=n\Delta t$. Initialize the terminal column with $V_i^N=-e^{-\gamma s_i}$.

**Backward induction:** For $n=N-1,\ldots,0$, calculate the spatial slope from the next time level, $dV_i=(V_{i+1}^{n+1}-V_i^{n+1})/\Delta s$, and use the deposit and withdrawal switching expressions to select either the maximum control rate or zero (bang-bang controls).

**Spatial operator:** The diffusion coefficient is $A_i=\tfrac12(g^\ast)^2s_i^2$. The drift is $B_i=-\sigma^2s_i/(4D^\ast)+\lambda\omega_i^n-\nu_i^n$, split into $B_i^+=\max(B_i,0)$ and $B_i^- =\max(-B_i,0)$ for upwinding. The reaction coefficient is

```math
C_i=-\gamma\left(\frac{\bar a}{\ln\alpha}s_i-\frac{\kappa_{\mathrm{loc}}}{\ln^2(\alpha/x^\ast)}\right)
    +\gamma(1+\ell_\omega)\omega_i^n
    -\gamma(\lambda-\ell_\nu)\nu_i^n.
```

**Explicit update:** The notebook forms

```math
\begin{aligned}
p_{\mathrm{up},i}&=\frac{\Delta t A_i}{\Delta s^2}+\frac{\Delta t B_i^+}{\Delta s},\\[0pt]
p_{\mathrm{down},i}&=\frac{\Delta t A_i}{\Delta s^2}+\frac{\Delta t B_i^-}{\Delta s},\\[0pt]
p_{\mathrm{center},i}&=1-\frac{2\Delta t A_i}{\Delta s^2}
-\frac{\Delta t(B_i^++B_i^-)}{\Delta s}+\Delta t C_i,
\end{aligned}
```

then updates interior values by

```math
V_i^n=p_{\mathrm{up},i}V_{i+1}^{n+1}
     +p_{\mathrm{down},i}V_{i-1}^{n+1}
     +p_{\mathrm{center},i}V_i^{n+1}.
```

**Boundaries:** At $s=0$, withdrawal is zero and the lower-boundary update omits a lower ghost node. At $s=s_{\max}$, deposit is zero and the solver uses $V_{I+1}^{n+1}=(V_I^{n+1})^2/V_{I-1}^{n+1}$ as an extrapolated upper ghost value, corresponding to zero second difference of $\ln(-V)$.

**Time-step selection:** A CFL-style rate bound is computed from the maximum diffusion, drift, and reaction contributions; the time step is chosen no larger than its reciprocal.

This is an explicit, first-order-in-time finite-difference scheme with central diffusion, upwind drift, and backward time marching from maturity.
