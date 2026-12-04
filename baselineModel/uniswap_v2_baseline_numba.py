"""Numba-accelerated solver for the Uniswap V2 baseline HJB model.

Drop-in replacement for the notebooks' HJB_Single_Simulation(): same arguments,
same return tuple (V_history, policy_history, V_S_history, dt, time_step), and the
same explicit upwind scheme. The backward time loop is a compiled, allocation-free
kernel that releases the GIL, so all sensitivity runs execute concurrently in threads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _hjb_time_loop(p_up, p_center, p_down, beta, b0, gamma_calc, ds, s_1d,
                   time_step, saved_steps, V_history, policy_history, V_S_history):
    n_s = p_up.shape[0]
    num_saved = saved_steps.shape[0] - 1
    V_future = -np.exp(-gamma_calc * s_1d)
    V_current = np.empty(n_s)
    V_history[num_saved, :] = V_future

    save_idx = num_saved - 1

    for n in range(time_step - 1, -1, -1):
        saving = save_idx >= 0 and n == saved_steps[save_idx]

        for i in range(n_s):
            best = -np.inf
            best_a = 0
            for a in range(3):
                if i == 0:
                    if b0[a] < 0.0:
                        continue
                    e_v = p_up[0, a] * V_future[1] + p_center[0, a] * V_future[0]
                elif i == n_s - 1:
                    e_v = p_down[i, a] * V_future[i - 1] + p_center[i, a] * V_future[i]
                else:
                    e_v = (p_up[i, a] * V_future[i + 1]
                           + p_center[i, a] * V_future[i]
                           + p_down[i, a] * V_future[i - 1])
                val = e_v * beta[i, a]
                if val > best:
                    best = val
                    best_a = a
            V_current[i] = best
            if saving:
                policy_history[save_idx, i] = best_a

        if saving:
            V_history[save_idx, :] = V_current
            V_S_history[save_idx, 0] = (V_current[1] - V_current[0]) / ds
            for i in range(1, n_s - 1):
                V_S_history[save_idx, i] = (V_current[i + 1] - V_current[i - 1]) / (2.0 * ds)
            V_S_history[save_idx, n_s - 1] = (V_current[n_s - 1] - V_current[n_s - 2]) / ds
            save_idx -= 1

        V_future[:] = V_current


def HJB_Single_Simulation(a_val, c_true_val, scaling_factor, s_max, lambda_val, sigma_tilde, sigma_hat,
                          gamma_calc, omega_max, nu_max, s_1d, ds, s_1d_column, omega, nu,
                          terminal_time, s_step, time_step_saved):

    c = c_true_val / scaling_factor

    b_max = np.abs(a_val - (sigma_tilde**2) / 8) * s_max + lambda_val * omega_max
    sig_max = (sigma_hat**2 / 8) * (s_max**2)
    dt_max = np.minimum((ds**2) / (b_max * ds + 2 * sig_max + 1e-12),
                        (1 - 1e-6) / (gamma_calc * (omega_max + c)))

    time_step = int(np.ceil(terminal_time / dt_max))
    dt = terminal_time / time_step

    b = (a_val - (sigma_tilde**2) / 8) * s_1d_column + lambda_val * omega - nu
    sig = (sigma_hat**2 / 8) * (s_1d_column**2) + 1e-10
    abs_b = np.abs(b)

    ind = (omega + nu > 0).astype(float)
    beta = np.exp(dt * gamma_calc * (omega - lambda_val * nu) + dt * c * gamma_calc * ind)

    p_up = dt * ((abs_b + b) / (2 * ds) + sig / (ds**2))
    p_down = dt * ((abs_b - b) / (2 * ds) + sig / (ds**2))
    p_center = 1 - dt * (abs_b / ds + 2 * sig / (ds**2))

    p_up[0, :] = p_up[0, :] + p_down[0, :]
    p_down[0, :] = 0
    p_down[-1, :] = p_down[-1, :] + p_up[-1, :]
    p_up[-1, :] = 0

    beta = np.ascontiguousarray(np.broadcast_to(beta, p_up.shape))

    num_saved_steps = min(time_step, time_step_saved)
    saved_steps = np.round(np.linspace(0, time_step, num_saved_steps + 1)).astype(np.int64)

    V_history = np.zeros((num_saved_steps + 1, s_step + 1))
    policy_history = np.zeros((num_saved_steps + 1, s_step + 1))
    V_S_history = np.zeros((num_saved_steps + 1, s_step + 1))

    _hjb_time_loop(p_up, p_center, p_down, beta, np.ascontiguousarray(b[0, :]),
                   float(gamma_calc), float(ds), np.ascontiguousarray(s_1d),
                   time_step, saved_steps, V_history, policy_history, V_S_history)

    # Same convention as the original notebooks: dt and step count refer to the saved grid.
    time_step = num_saved_steps
    dt = terminal_time / time_step

    return V_history, policy_history, V_S_history, dt, time_step


def run_sensitivity_studies(c_true_array, a_array, a_baseline, c_baseline, scaling_factor, s_max,
                            lambda_val, sigma_tilde, sigma_hat, gamma_calc, omega_max, nu_max,
                            s_1d, ds, s_1d_column, omega, nu, terminal_time, s_step, time_step_saved,
                            max_workers=None):
    """Run every cost and APR sensitivity solve concurrently; return (result_c, result_a)."""

    common = (s_max, lambda_val, sigma_tilde, sigma_hat, gamma_calc, omega_max,
              nu_max, s_1d, ds, s_1d_column, omega, nu, terminal_time, s_step, time_step_saved)

    jobs = [(a_baseline, c_val) for c_val in c_true_array] + [(a_val, c_baseline) for a_val in a_array]

    def _run(job):
        a_val, c_val = job
        return HJB_Single_Simulation(a_val, c_val, scaling_factor, *common)

    with ThreadPoolExecutor(max_workers=max_workers or len(jobs)) as pool:
        results = list(pool.map(_run, jobs))

    n_c = len(c_true_array)
    return results[:n_c], results[n_c:]
