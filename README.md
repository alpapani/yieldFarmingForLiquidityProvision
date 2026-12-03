# Yield Farming For Liquidity Provision
Numerical simulations of HJB equations for in the paper "Yield Farming for Liquidity Provision" by Li, Papanicolaou and Schoenleber.
[Read the paper on SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4422213).

There are 3 examples: 

1. **The baseline model:** a constant-product AMM with constant model parameters
2. **The endogenous APR model:** a constant-product AMM with an APR functions that depends on the pool's TVL
3. **The v4 hook model:** a concentrated-liquidity AMM with a hook that continuously repositions the liquidity range.

The codes use finite-difference methods that satisfy the monotonicity condition of Barles and Souganidis, which along with scheme accuracy and CFL stability ensures that the numerical solution is an approximation of the PDEs viscosity solution.
