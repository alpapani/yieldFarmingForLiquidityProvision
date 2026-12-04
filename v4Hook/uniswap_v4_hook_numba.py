"""Numba solver for the Uniswap V4 hook notebooks' explicit MCA scheme.

Uniswap_V3_MCA retains the original name, arguments, and (V, Opt_Omega, Opt_Nu)
return tuple. Optional saved_steps selects columns of the original full history,
including repeated indices. Terminal controls remain zero. No fast-math is used.

run_alpha_sensitivity runs the alpha cases in GIL-free threads and writes the
original NPZ filenames, array shapes, and metadata. The notebooks still compute
their common CFL mesh and use their original parameters and plotting cells.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _mca_time_loop(terminal, p_up, p_down, p_center, gamma_omega, gamma_nu,
                   lambda_in, omega_bar, nu_bar, ds, n_steps, saved_steps,
                   values, omegas, nus):
    n_s = terminal.size
    future = terminal.copy()
    current = np.empty(n_s)
    save_idx = saved_steps.size - 1

    while save_idx >= 0 and saved_steps[save_idx] == n_steps:
        values[save_idx, :] = future
        save_idx -= 1

    for n in range(n_steps - 1, -1, -1):
        saving = save_idx >= 0 and saved_steps[save_idx] == n
        for i in range(n_s):
            deposit = False
            withdraw = False
            if i < n_s - 1:
                derivative = (future[i + 1] - future[i]) / ds
                deposit = gamma_omega * future[i] + lambda_in * derivative > 0.0
            if i > 0:
                derivative = (future[i] - future[i - 1]) / ds
                withdraw = -gamma_nu * future[i] - derivative > 0.0

            action = int(deposit) + 2 * int(withdraw)
            if i == 0:
                current[i] = (p_up[i, action] * future[i + 1]
                              + p_center[i, action] * future[i])
            elif i == n_s - 1:
                ghost = future[i] ** 2 / future[i - 1]
                current[i] = (p_up[i, action] * ghost
                              + p_down[i, action] * future[i - 1]
                              + p_center[i, action] * future[i])
            else:
                current[i] = (p_up[i, action] * future[i + 1]
                              + p_down[i, action] * future[i - 1]
                              + p_center[i, action] * future[i])
            if saving:
                omegas[save_idx, i] = omega_bar if deposit else 0.0
                nus[save_idx, i] = nu_bar if withdraw else 0.0

        if saving:
            values[save_idx, :] = current
            save_idx -= 1
            # Rounded snapshot times can select the same numerical time step.
            while save_idx >= 0 and saved_steps[save_idx] == n:
                values[save_idx, :] = current
                omegas[save_idx, :] = omegas[save_idx + 1, :]
                nus[save_idx, :] = nus[save_idx + 1, :]
                save_idx -= 1
        future, current = current, future


def Uniswap_V3_MCA(a_bar_in, c_cost_true_in, c_r_true_in, alpha_in, delta_in,
                   sigma_in, kappa_in, lambda_in, gamma_in, scaling_in, s_max_in,
                   omega_bar_in, nu_bar_in, I_in, ds_in, S_in, A_in, N_in, dt_in,
                   *, saved_steps=None):
    """Solve on the original mesh; return state-by-saved-time float64 arrays."""
    if saved_steps is None:
        saved_steps = np.arange(N_in + 1, dtype=np.int64)
    else:
        saved_steps = np.asarray(saved_steps)
        if saved_steps.ndim != 1 or not np.issubdtype(saved_steps.dtype, np.integer):
            raise ValueError("saved_steps must be a one-dimensional integer array")
        if (np.any(saved_steps < 0) or np.any(saved_steps > N_in)
                or np.any(saved_steps[1:] < saved_steps[:-1])):
            raise ValueError("saved_steps must be sorted indices between 0 and N_in")
        saved_steps = np.ascontiguousarray(saved_steps, dtype=np.int64)

    c_cost = c_cost_true_in / scaling_in
    l_omega = c_cost / omega_bar_in
    l_nu = c_cost / nu_bar_in
    c_r = c_r_true_in / scaling_in
    d = delta_in * np.log(alpha_in)
    E_tau = (2.0 * d / sigma_in**2) * np.tanh(d / 2.0)

    # The four control combinations are time-independent; only selection changes.
    omega = np.array([0.0, omega_bar_in, 0.0, omega_bar_in])
    nu = np.array([0.0, 0.0, nu_bar_in, nu_bar_in])
    S = np.asarray(S_in)[:, None]
    A = np.asarray(A_in)[:, None]
    B = -(sigma_in**2 / (8.0 * (1.0 - 1.0 / np.sqrt(alpha_in)))
          + ((1.0 - lambda_in) * kappa_in) / E_tau) * S + lambda_in * omega - nu
    B_plus = np.maximum(B, 0.0)
    B_minus = np.maximum(-B, 0.0)
    C = (-gamma_in * ((a_bar_in / (1.0 - 1.0 / np.sqrt(alpha_in))) * S - c_r / E_tau)
         + gamma_in * (1.0 + l_omega) * omega
         - gamma_in * (lambda_in - l_nu) * nu)
    p_up = (dt_in * A) / ds_in**2 + (dt_in * B_plus) / ds_in
    p_down = (dt_in * A) / ds_in**2 + (dt_in * B_minus) / ds_in
    p_center = (1.0 - (2.0 * dt_in * A) / ds_in**2
                - (dt_in * (B_plus + B_minus)) / ds_in + dt_in * C)

    shape = (saved_steps.size, I_in + 1)
    values = np.zeros(shape)
    omegas = np.zeros(shape)
    nus = np.zeros(shape)
    terminal = -np.exp(-gamma_in * np.asarray(S_in))
    _mca_time_loop(terminal, p_up, p_down, p_center,
                   gamma_in * (1.0 + l_omega), gamma_in * (lambda_in - l_nu),
                   lambda_in, omega_bar_in, nu_bar_in, ds_in, N_in, saved_steps,
                   values, omegas, nus)
    return values.T, omegas.T, nus.T


def run_alpha_sensitivity(alpha_array, a_bar_base, c_cost_true_base, c_r_true_base,
                          delta_base, sigma, lambda_factor, gamma, scaling_factor,
                          s_max, omega_bar, nu_bar, I, ds, S, A, N_Alpha, dt_Alpha,
                          idx_saved_Alpha, dt_saved, N_saved, parameter_set,
                          *, max_workers=None):
    """Solve and save all alpha cases concurrently; return filenames in input order.

    Each worker retains only the requested snapshots and releases them after
    writing its NPZ file. Worker exceptions propagate to the notebook.
    """
    def run_case(job):
        idx, alpha = job
        kappa = (
            (alpha**(-(1.0 - delta_base) / 2.0) - alpha**(-(1.0 + delta_base) / 2.0))
            / (2.0 * (2.0 - alpha**(-(1.0 - delta_base) / 2.0)
                      - alpha**(-(1.0 + delta_base) / 2.0)))
        )
        d = delta_base * np.log(alpha)
        E_tau = (2.0 * d / sigma**2) * np.tanh(d / 2.0)
        V, Omega, Nu = Uniswap_V3_MCA(
            a_bar_base, c_cost_true_base, c_r_true_base, alpha, delta_base, sigma,
            kappa, lambda_factor, gamma, scaling_factor, s_max, omega_bar, nu_bar,
            I, ds, S, A, N_Alpha, dt_Alpha, saved_steps=idx_saved_Alpha,
        )
        file_name = f"Alpha_sensitivity_{idx}_{parameter_set}.npz"
        np.savez_compressed(
            file_name, V=V, Opt_Omega=Omega, Opt_Nu=Nu, a_bar=a_bar_base,
            c_cost_true=c_cost_true_base, c_r_true=c_r_true_base, alpha=alpha,
            delta=delta_base, kappa=kappa, E_tau=E_tau, S=S, dt=dt_saved, N=N_saved,
        )
        return file_name

    with ThreadPoolExecutor(max_workers=max_workers or len(alpha_array)) as pool:
        return list(pool.map(run_case, enumerate(alpha_array)))
