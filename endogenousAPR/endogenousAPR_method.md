# PDE and Numerical Scheme for the Endogenous-APR LP Model

This note describes the value-function PDE and CUDA solver implemented by the
`*CUDA0.ipynb` notebooks in this directory. The notebooks delegate the HJB
iteration to [`uniswap_v2_apr_cuda0.py`](./uniswap_v2_apr_cuda0.py), pin execution
to CUDA device 0, and use a two-dimensional explicit Markov-chain
finite-difference approximation in log stake and log pool states.

The solver is shared by the USDC-WETH-USD, USDC-WETH-ETH, WBTC-USDC-USD,
and WBTC-WETH-ETH variants. Each notebook supplies its pool-specific
parameters and runs the model on the GPU through
`run_single_simulation_cuda0(...)`. The kernel stores value and policy
history snapshots and writes HDF5 results, while the notebooks handle
deserialization and figure generation.

## PDE

Let $s$ denote staked wealth and $y$ the pool-size state, and define the log states

$$
x=\ln s,\qquad z=\ln y.
$$

The value function is $V(t,x,z)$. The endogenous APR field used by the notebook is

$$
A(x,z)=\min\left(\frac{\beta_0}{(\beta_1(e^x+e^z)+\beta_2)^\eta},10\right),
$$

where the cap at $10$ is applied in the code. The non-control drifts in log space are

$$
b_x^0=A(x,z)-\frac{\sigma^2}{4},\qquad
b_z=(1+\epsilon)\left(A(x,z)-\frac{\sigma^2}{8}\right)-\frac{\sigma^2}{8}.
$$

For deposit rate $\omega\in[0,\bar\omega]$ and withdrawal rate $\nu\in[0,\bar\nu]$, the controlled HJB equation in the interior is

$$
\begin{aligned}
0={}&V_t+\frac{\sigma^2}{8}\left(V_{xx}+2V_{xz}+V_{zz}\right)
+b_x^0V_x+b_zV_z\\
&+\max_{0\leq\omega\leq\bar\omega}
\omega\left[\lambda e^{-x}V_x+\gamma(1+\ell_\omega)V\right]
+\max_{0\leq\nu\leq\bar\nu}
\nu\left[-e^{-x}V_x-\gamma(\lambda-\ell_\nu)V\right].
\end{aligned}
$$

The terminal value at maturity is

$$
V(T,x,z)=-\exp\!\left(-\gamma e^x\right).
$$

The friction terms are calculated from the scaled model parameters as

$$
\ell_\omega=\frac{c_{\mathrm{loc}}}{\bar\omega},\qquad
\ell_\nu=\frac{c_{\mathrm{loc}}}{\bar\nu}.
$$

Inside each simulation, $c$, $\bar\omega$, and $\bar\nu$ are divided by `scaling_factor`; their ratios above therefore use the localized quantities. The yield parameters are also transformed before the APR field is evaluated: $\beta_0=\beta_{0,\mathrm{true}}M^{-\eta}$ and $\beta_2=\beta_{2,\mathrm{true}}/M$, with $M=$ `scaling_factor` and $\beta_1=1$. The implementation also scales $\gamma$ by $M$, i.e. $\gamma=\gamma_{\mathrm{true}}M$, before forming the terminal value and control Hamiltonians.

The two control Hamiltonians are separable and linear in their respective rates, so the optimal controls are bang-bang. At each grid point the implementation selects $\omega=\bar\omega$ when

$$
\mathcal D=\lambda e^{-x}D_x^+V+\gamma(1+\ell_\omega)V>0,
$$

and otherwise sets $\omega=0$. It selects $\nu=\bar\nu$ when

$$
\mathcal W=-e^{-x}D_x^-V-\gamma(\lambda-\ell_\nu)V>0,
$$

and otherwise sets $\nu=0$. Here $D_x^+$ and $D_x^-$ are the forward and backward spatial differences of the value function at the next time level.

## Numerical scheme

**Log grid:** The solver creates uniform arrays over $[x_{\min},x_{\max}]$ and $[z_{\min},z_{\max}]$, with $x_{\min}=\ln s_{\min}$, $x_{\max}=\ln s_{\max}$, $z_{\min}=\ln y_{\min}$, and $z_{\max}=\ln y_{\max}$. The value and policy arrays are two-dimensional in space; selected time slices are saved to history arrays.

**Backward time stepping:** The terminal condition initializes the working value slice. The solver then marches backward from $T$ to $0$, choosing the controls from one-sided differences of the current (next-time) slice before assembling the spatial operator.

**Upwind Markov-chain stencil:** For the controlled drifts

$$
b_x=b_x^0+(\lambda\omega-\nu)e^{-x},\qquad b_z=b_z(x,z),
$$
write $b^+=\max(b,0)$ and $b^-=\max(-b,0)$ componentwise. The solver uses central diffusion coefficients

$$
D_{xx}=\frac{\sigma^2}{8\Delta x^2},\qquad
D_{zz}=\frac{\sigma^2}{8\Delta z^2},\qquad
D_{xz}=\frac{\sigma^2}{8\Delta x\Delta z}.
$$

For an interior node, the transition weights are

$$
\begin{aligned}
p_x^+&=\Delta t\left(\frac{b_x^+}{\Delta x}+D_{xx}-D_{xz}\right),&
 p_x^-&=\Delta t\left(\frac{b_x^-}{\Delta x}+D_{xx}-D_{xz}\right),\\
p_z^+&=\Delta t\left(\frac{b_z^+}{\Delta z}+D_{zz}-D_{xz}\right),&
 p_z^-&=\Delta t\left(\frac{b_z^-}{\Delta z}+D_{zz}-D_{xz}\right),\\
p_{xz}&=\Delta t D_{xz}.
\end{aligned}
$$

The mixed-diffusion transitions go to the northeast and southwest diagonal neighbors. The reaction rate from the controls is

$$
r=\gamma\omega(1+\ell_\omega)-\gamma\nu(\lambda-\ell_\nu),
$$
which is added to the center weight:

$$
p_{\mathrm{stay}}=1-(p_x^++p_x^-+p_z^++p_z^-+2p_{xz})+\Delta t\,r.
$$

The next earlier value is the weighted sum of the four axial neighbors, the two diagonal neighbors (each with weight $p_{xz}$), and the center value. This is an explicit, first-order-in-time update with upwind advection, central second-order diffusion, and the mixed derivative represented by the diagonal transitions.

**Boundaries:** The CUDA kernel assembles the edges and corners without
ghost nodes.

- At $x=x_{\min}$, withdrawal is forced to zero and outward $x$ transitions
  are omitted.
- At $x=x_{\max}$, deposit is forced to zero and withdrawal is set to
  $\bar\nu$. Right-edge $x$ diffusion is folded inward by doubling the
  corresponding diffusion coefficient.
- At $z=z_{\min}$, only inward/upward $z$ transitions are retained.
- At $z=z_{\max}$, $z$ diffusion is reflected inward by doubling the
  corresponding diffusion coefficient.
- Mixed $xz$ transitions are retained at interior nodes and top-right
  boundary nodes where the CUDA stencil lists them, and are omitted from
  boundaries whose state-reflection formula does not include them.

These rules make the edge and corner formulas differ from the generic
interior stencil; $p_{\mathrm{stay}}$ is always recomputed so that the
weights at that node sum to $1+\Delta t\,r$ before the center value is
added.

**Time-step restriction:** The CUDA implementation obtains a global bound
from the maximum APR and grid extremes:

$$
b_x^{\max}=A_{\max}+(\lambda\bar\omega)e^{-x_{\min}}
+\frac{\sigma^2}{4},
\qquad
b_z^{\max}=(1+\epsilon)A_{\max}+\frac{\sigma^2}{8},
$$

where $A_{\max}$ is the capped APR evaluated at $(x_{\min},z_{\min})$ and
$\bar\omega$ is already scaled. It computes

$$
\Delta t_{\max}^{-1}=
\frac{b_x^{\max}}{\Delta x}
+\frac{b_z^{\max}}{\Delta z}
+\frac{\sigma^2}{4\Delta x^2}
+\frac{\sigma^2}{4\Delta z^2}
-\frac{\sigma^2}{4\Delta x\Delta z}.
$$

The code takes $N=\lceil T/\Delta t_{\max}\rceil$ steps and resets
$\Delta t=T/N$, ensuring the final step lands exactly at maturity while
not exceeding the computed bound. It also reports a viscosity warning when
$\max(\Delta x,\Delta z)\geq
\sigma^2/(4\max(b_x^{\max},b_z^{\max}))$.

**Grid-spacing implementation detail:** The notebook sets `dz = dx`, but constructs `z_grid` independently from `z_min` to `z_max` with `y_step` points. Thus the finite-difference operator assumes an isotropic log-space mesh even when $(z_{\max}-z_{\min})/y_{\mathrm{step}}$ differs from `dx`. The numerical spacing used by the stencil should be kept consistent with the coordinates in `z_grid` if the intended discretization is a uniform grid in each coordinate.
