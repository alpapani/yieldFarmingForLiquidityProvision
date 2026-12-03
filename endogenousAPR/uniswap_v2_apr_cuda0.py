from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import h5py
import numpy as np
from numba import cuda


@dataclass(frozen=True)
class ModelConfig:
    scaling_factor: float = 75.0
    beta_0_true: float = 5753.1863
    beta_1_true: float = 1.0
    beta_2_true: float = 1.0
    eta_true: float = 1.8104
    sigma: float = 0.5642
    lambda_rate: float = 0.997
    t_final: float = 3.0
    epsilon_base: float = 0.01
    s_min: float = 0.01
    s_max: float = 3.3
    y_max: float = 20.0
    s_step: int = 1000
    parameter_set: str = "USDC-WETH_USD"


def build_default_parameters(cfg: ModelConfig) -> dict[str, np.ndarray | float]:
    omega_max_true = (1.0 * 2500.0) / 1_000_000.0
    gamma_true = (0.0002 * 1_000_000.0) / 2500.0
    return {
        "omega_max_true": omega_max_true,
        "nu_max_true": omega_max_true,
        "gamma_true": gamma_true,
        "gamma_array_true": np.array([0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006]) * (1_000_000.0 / 2500.0),
        "c_base_true": (0.06 * 2500.0) / 1_000_000.0,
        "c_array_true": (np.array([0.06, 0.08, 0.1, 0.2, 0.22, 0.25]) * 2500.0) / 1_000_000.0,
        "epsilon_array": np.array([0.0, 0.01, 0.1, 0.5, 0.7, 0.9]),
        "y_min": cfg.s_min,
    }


def parse_time_points(time_points: str, t_final: float) -> np.ndarray:
    values = np.array([float(v.strip()) for v in time_points.split(",") if v.strip() != ""], dtype=np.float64)
    if values.size == 0:
        raise ValueError("No save points provided.")
    if np.any(values < 0.0) or np.any(values > t_final):
        raise ValueError(f"All save points must be in [0, {t_final}].")
    return np.sort(values)[::-1]


@cuda.jit
def hjb_step_kernel(
    v_old,
    v_new,
    omega_opt,
    nu_opt,
    apr_matrix,
    exp_neg_x,
    dt,
    dx,
    dz,
    sigma,
    gamma,
    epsilon_val,
    lambda_rate,
    l_omega,
    l_nu,
    omega_max,
    nu_max,
    s_step,
    y_step,
):
    i, j = cuda.grid(2)
    if i > s_step or j > y_step:
        return

    diff_xx = (sigma * sigma) / (8.0 * dx * dx)
    diff_zz = (sigma * sigma) / (8.0 * dz * dz)
    diff_xz = (sigma * sigma) / (8.0 * dx * dz)

    if i < s_step:
        dx_plus = (v_old[i + 1, j] - v_old[i, j]) / dx
    else:
        dx_plus = 0.0

    if i > 0:
        dx_minus = (v_old[i, j] - v_old[i - 1, j]) / dx
    else:
        dx_minus = 0.0

    d_val = lambda_rate * exp_neg_x[i, j] * dx_plus + gamma * (1.0 + l_omega) * v_old[i, j]
    w_val = -exp_neg_x[i, j] * dx_minus - gamma * (lambda_rate - l_nu) * v_old[i, j]

    omega = omega_max if d_val > 0.0 else 0.0
    nu = nu_max if w_val > 0.0 else 0.0

    if i == 0:
        nu = 0.0
    if i == s_step:
        omega = 0.0
        nu = nu_max

    omega_opt[i, j] = omega
    nu_opt[i, j] = nu

    b_x = apr_matrix[i, j] + (lambda_rate * omega - nu) * exp_neg_x[i, j] - (sigma * sigma) / 4.0
    b_z = (1.0 + epsilon_val) * (apr_matrix[i, j] - (sigma * sigma) / 8.0) - (sigma * sigma) / 8.0

    bx_pos = b_x if b_x > 0.0 else 0.0
    bx_neg = -b_x if b_x < 0.0 else 0.0
    bz_pos = b_z if b_z > 0.0 else 0.0
    bz_neg = -b_z if b_z < 0.0 else 0.0

    p_x_plus = dt * (bx_pos / dx + diff_xx - diff_xz)
    p_x_minus = dt * (bx_neg / dx + diff_xx - diff_xz)
    p_z_plus = dt * (bz_pos / dz + diff_zz - diff_xz)
    p_z_minus = dt * (bz_neg / dz + diff_zz - diff_xz)
    p_xz_diag = dt * diff_xz

    r_val = omega * gamma * (1.0 + l_omega) - nu * gamma * (lambda_rate - l_nu)

    if i > 0 and i < s_step and j > 0 and j < y_step:
        p_stay = 1.0 - (p_x_plus + p_x_minus + p_z_plus + p_z_minus + 2.0 * p_xz_diag) + (dt * r_val)
        v_new[i, j] = (
            p_x_plus * v_old[i + 1, j]
            + p_x_minus * v_old[i - 1, j]
            + p_z_plus * v_old[i, j + 1]
            + p_z_minus * v_old[i, j - 1]
            + p_xz_diag * v_old[i + 1, j + 1]
            + p_xz_diag * v_old[i - 1, j - 1]
            + p_stay * v_old[i, j]
        )
        return

    if i == s_step and j > 0 and j < y_step:
        p_x_minus_r = dt * 2.0 * (diff_xx - diff_xz)
        p_z_plus_r = dt * (bz_pos / dz + diff_zz - diff_xz)
        p_z_minus_r = dt * (bz_neg / dz + diff_zz - diff_xz)
        p_xz_diag_r = dt * diff_xz
        p_stay_r = 1.0 - (p_x_minus_r + p_z_plus_r + p_z_minus_r + 2.0 * p_xz_diag_r) + (dt * r_val)
        v_new[i, j] = (
            p_x_minus_r * v_old[i - 1, j]
            + p_z_plus_r * v_old[i, j + 1]
            + p_z_minus_r * v_old[i, j - 1]
            + p_xz_diag_r * v_old[i - 1, j + 1]
            + p_xz_diag_r * v_old[i - 1, j - 1]
            + p_stay_r * v_old[i, j]
        )
        return

    if j == 0 and i > 0 and i < s_step:
        p_x_plus_b = dt * (bx_pos / dx + diff_xx)
        p_x_minus_b = dt * (bx_neg / dx + diff_xx)
        p_z_plus_b = dt * (bz_pos / dz)
        p_stay_b = 1.0 - (p_x_plus_b + p_x_minus_b + p_z_plus_b) + (dt * r_val)
        v_new[i, j] = (
            p_x_plus_b * v_old[i + 1, j]
            + p_x_minus_b * v_old[i - 1, j]
            + p_z_plus_b * v_old[i, j + 1]
            + p_stay_b * v_old[i, j]
        )
        return

    if j == y_step and i > 0 and i < s_step:
        p_x_plus_t = dt * (bx_pos / dx + diff_xx - diff_xz)
        p_x_minus_t = dt * (bx_neg / dx + diff_xx - diff_xz)
        p_z_minus_t = dt * 2.0 * (diff_zz - diff_xz)
        p_xz_diag_t = dt * diff_xz
        p_stay_t = 1.0 - (p_x_plus_t + p_x_minus_t + p_z_minus_t + 2.0 * p_xz_diag_t) + (dt * r_val)
        v_new[i, j] = (
            p_x_plus_t * v_old[i + 1, j]
            + p_x_minus_t * v_old[i - 1, j]
            + p_z_minus_t * v_old[i, j - 1]
            + p_xz_diag_t * v_old[i + 1, j - 1]
            + p_xz_diag_t * v_old[i - 1, j - 1]
            + p_stay_t * v_old[i, j]
        )
        return

    if i == s_step and j == 0:
        p_x_minus_br = dt * (2.0 * diff_xx)
        p_z_plus_br = dt * (bz_pos / dz)
        p_stay_br = 1.0 - (p_x_minus_br + p_z_plus_br) + (dt * r_val)
        v_new[i, j] = p_x_minus_br * v_old[i - 1, j] + p_z_plus_br * v_old[i, j + 1] + p_stay_br * v_old[i, j]
        return

    if i == s_step and j == y_step:
        p_x_minus_tr = dt * 2.0 * (diff_xx - diff_xz)
        p_z_minus_tr = dt * 2.0 * (diff_zz - diff_xz)
        p_xz_diag_tr = dt * diff_xz
        p_stay_tr = 1.0 - (p_x_minus_tr + p_z_minus_tr + p_xz_diag_tr) + (dt * r_val)
        v_new[i, j] = (
            p_x_minus_tr * v_old[i - 1, j]
            + p_z_minus_tr * v_old[i, j - 1]
            + p_xz_diag_tr * v_old[i - 1, j - 1]
            + p_stay_tr * v_old[i, j]
        )
        return

    if i == 0 and j > 0 and j < y_step:
        p_x_plus_l = dt * (bx_pos / dx)
        p_z_plus_l = dt * (bz_pos / dz + diff_zz)
        p_z_minus_l = dt * (bz_neg / dz + diff_zz)
        p_stay_l = 1.0 - (p_x_plus_l + p_z_plus_l + p_z_minus_l) + (dt * r_val)
        v_new[i, j] = p_x_plus_l * v_old[i + 1, j] + p_z_plus_l * v_old[i, j + 1] + p_z_minus_l * v_old[i, j - 1] + p_stay_l * v_old[i, j]
        return

    if i == 0 and j == 0:
        p_x_plus_bl = dt * (bx_pos / dx)
        p_z_plus_bl = dt * (bz_pos / dz)
        p_stay_bl = 1.0 - (p_x_plus_bl + p_z_plus_bl) + (dt * r_val)
        v_new[i, j] = p_x_plus_bl * v_old[i + 1, j] + p_z_plus_bl * v_old[i, j + 1] + p_stay_bl * v_old[i, j]
        return

    if i == 0 and j == y_step:
        p_x_plus_tl = dt * (bx_pos / dx)
        p_z_minus_tl = dt * (2.0 * diff_zz)
        p_stay_tl = 1.0 - (p_x_plus_tl + p_z_minus_tl) + (dt * r_val)
        v_new[i, j] = p_x_plus_tl * v_old[i + 1, j] + p_z_minus_tl * v_old[i, j - 1] + p_stay_tl * v_old[i, j]
        return


def run_single_simulation_cuda0(
    c_val: float,
    epsilon_val: float,
    beta_0: float,
    beta_1: float,
    beta_2: float,
    eta: float,
    sigma: float,
    gamma: float,
    lambda_rate: float,
    omega_max: float,
    nu_max: float,
    t_final: float,
    dx: float,
    dz: float,
    x_min: float,
    z_min: float,
    x_mesh: np.ndarray,
    z_mesh: np.ndarray,
    time_point_save: np.ndarray,
    scaling_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], bool]:
    omega_max_scaled = omega_max / scaling_factor
    nu_max_scaled = nu_max / scaling_factor
    c_scaled = c_val / scaling_factor

    l_omega = c_scaled / omega_max_scaled
    l_nu = c_scaled / nu_max_scaled

    apr_max = np.clip(beta_0 / (beta_1 * (np.exp(z_min) + np.exp(x_min)) + beta_2) ** eta, a_min=None, a_max=10.0)
    b_x_max_bound = apr_max + (lambda_rate * omega_max_scaled) * np.exp(-x_min) + (sigma**2) / 4.0
    b_z_max_bound = (1.0 + epsilon_val) * apr_max + (sigma**2) / 8.0

    dt_max = 1.0 / (
        (b_x_max_bound / dx)
        + (b_z_max_bound / dz)
        + (sigma**2) / (4.0 * dx**2)
        + (sigma**2) / (4.0 * dz**2)
        - (sigma**2) / (4.0 * dx * dz)
    )
    time_step = int(np.ceil(t_final / dt_max))
    dt = t_final / time_step

    save_steps_indices = np.array([int(np.round(t / dt)) for t in time_point_save], dtype=np.int64)
    h_max = max(dx, dz)
    b_drift_max = max(b_x_max_bound, b_z_max_bound)
    viscosity_limit = (sigma**2) / (4.0 * b_drift_max)
    viscosity_warning = bool(h_max >= viscosity_limit)

    apr_matrix = np.clip(beta_0 / (beta_1 * (np.exp(z_mesh) + np.exp(x_mesh)) + beta_2) ** eta, a_min=None, a_max=10.0)
    exp_neg_x = np.exp(-x_mesh)
    terminal_v = -np.exp(-gamma * np.exp(x_mesh))

    n_save = len(time_point_save)
    nx, ny = terminal_v.shape
    s_step = nx - 1
    y_step = ny - 1

    v_history = np.zeros((n_save, nx, ny), dtype=np.float64)
    omega_history = np.zeros((n_save, nx, ny), dtype=np.float64)
    nu_history = np.zeros((n_save, nx, ny), dtype=np.float64)
    v_history[0, :, :] = terminal_v

    d_v_old = cuda.to_device(terminal_v)
    d_v_new = cuda.device_array_like(d_v_old)
    d_omega = cuda.device_array_like(d_v_old)
    d_nu = cuda.device_array_like(d_v_old)
    d_apr = cuda.to_device(apr_matrix)
    d_exp_neg_x = cuda.to_device(exp_neg_x)

    threads = (16, 16)
    blocks = ((nx + threads[0] - 1) // threads[0], (ny + threads[1] - 1) // threads[1])

    save_ptr = 1
    for n in range(time_step - 1, -1, -1):
        hjb_step_kernel[blocks, threads](
            d_v_old,
            d_v_new,
            d_omega,
            d_nu,
            d_apr,
            d_exp_neg_x,
            dt,
            dx,
            dz,
            sigma,
            gamma,
            epsilon_val,
            lambda_rate,
            l_omega,
            l_nu,
            omega_max_scaled,
            nu_max_scaled,
            s_step,
            y_step,
        )

        while save_ptr < len(save_steps_indices) and n <= save_steps_indices[save_ptr]:
            cuda.synchronize()
            v_history[save_ptr, :, :] = d_v_new.copy_to_host()
            omega_history[save_ptr, :, :] = d_omega.copy_to_host()
            nu_history[save_ptr, :, :] = d_nu.copy_to_host()
            save_ptr += 1

        d_v_old, d_v_new = d_v_new, d_v_old

    diagnostics = {
        "APR_max": float(apr_max),
        "b_x_max_bound": float(b_x_max_bound),
        "b_z_max_bound": float(b_z_max_bound),
        "dt": float(dt),
        "h_max": float(h_max),
        "viscosity_limit": float(viscosity_limit),
    }
    return v_history, omega_history, nu_history, diagnostics, viscosity_warning


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA:0-only USDC-WETH HJB runner.")
    parser.add_argument("--save-data", action="store_true", help="Write HDF5 outputs (default on).")
    parser.add_argument("--no-save-data", dest="save_data", action="store_false")
    parser.set_defaults(save_data=True)
    parser.add_argument("--save-points", type=str, default="3.0,1.5,0.0", help="Comma-separated saved times in [0,T].")
    parser.add_argument("--s-step", type=int, default=1000, help="Grid resolution in s and y dimensions.")
    args = parser.parse_args()

    if not cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment.")

    cuda.select_device(0)
    dev = cuda.get_current_device()
    dev_name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
    print(f"Using CUDA device 0: {dev_name}")

    cfg = ModelConfig(s_step=args.s_step)
    extra = build_default_parameters(cfg)
    t0 = time.perf_counter()

    scaling_factor = cfg.scaling_factor
    beta_0 = cfg.beta_0_true * (scaling_factor ** -cfg.eta_true)
    beta_1 = 1.0
    beta_2 = cfg.beta_2_true / scaling_factor
    eta = cfg.eta_true
    gamma = float(extra["gamma_true"]) * scaling_factor

    y_min = float(extra["y_min"])
    x_min = np.log(cfg.s_min)
    x_max = np.log(cfg.s_max)
    z_min = np.log(y_min)
    z_max = np.log(cfg.y_max)

    dx = (x_max - x_min) / cfg.s_step
    dz = dx

    x_grid = np.linspace(x_min, x_max, cfg.s_step + 1)
    z_grid = np.linspace(z_min, z_max, cfg.s_step + 1)
    x_mesh, z_mesh = np.meshgrid(x_grid, z_grid, indexing="ij")
    time_point_save = parse_time_points(args.save_points, cfg.t_final)
    print(f"Saving {len(time_point_save)} snapshot(s): {time_point_save.tolist()}")

    print("Starting cost sweep...")
    for i, c_val in enumerate(extra["c_array_true"]):
        print(f"  Cost run {i + 1}/{len(extra['c_array_true'])}: c={float(c_val)}")
        res = run_single_simulation_cuda0(
            c_val=float(c_val),
            epsilon_val=cfg.epsilon_base,
            beta_0=beta_0,
            beta_1=beta_1,
            beta_2=beta_2,
            eta=eta,
            sigma=cfg.sigma,
            gamma=gamma,
            lambda_rate=cfg.lambda_rate,
            omega_max=float(extra["omega_max_true"]),
            nu_max=float(extra["nu_max_true"]),
            t_final=cfg.t_final,
            dx=dx,
            dz=dz,
            x_min=x_min,
            z_min=z_min,
            x_mesh=x_mesh,
            z_mesh=z_mesh,
            time_point_save=time_point_save,
            scaling_factor=scaling_factor,
        )
        if args.save_data:
            with h5py.File(f"MCA_Cost_Run_{i}_{cfg.parameter_set}.h5", "w") as f_run:
                f_run.create_dataset("V_history", data=res[0])
                f_run.create_dataset("omega_history", data=res[1])
                f_run.create_dataset("nu_history", data=res[2])
                for k, v in res[3].items():
                    f_run.attrs[k] = v
                f_run.attrs["viscosity_warning"] = res[4]

    print("Starting gamma sweep...")
    for i, gamma_true_val in enumerate(extra["gamma_array_true"]):
        gamma_scaled = float(gamma_true_val) * scaling_factor
        print(f"  Gamma run {i + 1}/{len(extra['gamma_array_true'])}: gamma_true={float(gamma_true_val)}")
        res = run_single_simulation_cuda0(
            c_val=float(extra["c_base_true"]),
            epsilon_val=cfg.epsilon_base,
            beta_0=beta_0,
            beta_1=beta_1,
            beta_2=beta_2,
            eta=eta,
            sigma=cfg.sigma,
            gamma=gamma_scaled,
            lambda_rate=cfg.lambda_rate,
            omega_max=float(extra["omega_max_true"]),
            nu_max=float(extra["nu_max_true"]),
            t_final=cfg.t_final,
            dx=dx,
            dz=dz,
            x_min=x_min,
            z_min=z_min,
            x_mesh=x_mesh,
            z_mesh=z_mesh,
            time_point_save=time_point_save,
            scaling_factor=scaling_factor,
        )
        if args.save_data:
            with h5py.File(f"MCA_Gamma_Run_{i}_{cfg.parameter_set}.h5", "w") as f_run:
                f_run.create_dataset("V_history", data=res[0])
                f_run.create_dataset("omega_history", data=res[1])
                f_run.create_dataset("nu_history", data=res[2])
                for k, v in res[3].items():
                    f_run.attrs[k] = v
                f_run.attrs["viscosity_warning"] = res[4]

    if args.save_data:
        with h5py.File(f"MCA_Global_Params_2D_{cfg.parameter_set}.h5", "w") as f_params:
            params_grp = f_params.create_group("global_params")
            params_grp.attrs["scaling_factor"] = scaling_factor
            params_grp.attrs["beta_0_true"] = cfg.beta_0_true
            params_grp.attrs["beta_1_true"] = cfg.beta_1_true
            params_grp.attrs["beta_2_true"] = cfg.beta_2_true
            params_grp.attrs["eta_true"] = cfg.eta_true
            params_grp.attrs["beta_0"] = beta_0
            params_grp.attrs["beta_1"] = beta_1
            params_grp.attrs["beta_2"] = beta_2
            params_grp.attrs["eta"] = eta
            params_grp.attrs["sigma"] = cfg.sigma
            params_grp.attrs["gamma_true"] = float(extra["gamma_true"])
            params_grp.attrs["gamma"] = gamma
            params_grp.attrs["lambda_rate"] = cfg.lambda_rate
            params_grp.attrs["omega_max"] = float(extra["omega_max_true"])
            params_grp.attrs["nu_max"] = float(extra["nu_max_true"])
            params_grp.attrs["T"] = cfg.t_final
            params_grp.attrs["c_base_true"] = float(extra["c_base_true"])
            params_grp.attrs["epsilon_base"] = cfg.epsilon_base
            params_grp.attrs["s_min"] = cfg.s_min
            params_grp.attrs["s_max"] = cfg.s_max
            params_grp.attrs["y_min"] = y_min
            params_grp.attrs["y_max"] = cfg.y_max
            params_grp.attrs["s_step"] = cfg.s_step
            params_grp.attrs["y_step"] = cfg.s_step
            params_grp.attrs["x_min"] = x_min
            params_grp.attrs["x_max"] = x_max
            params_grp.attrs["z_min"] = z_min
            params_grp.attrs["z_max"] = z_max
            params_grp.attrs["dx"] = dx
            params_grp.attrs["dz"] = dz
            params_grp.create_dataset("time_point_save", data=time_point_save)
            params_grp.create_dataset("c_array_true", data=extra["c_array_true"])
            params_grp.create_dataset("epsilon_array", data=extra["epsilon_array"])
            params_grp.create_dataset("gamma_array_true", data=extra["gamma_array_true"])
            params_grp.create_dataset("x_grid", data=x_grid)
            params_grp.create_dataset("z_grid", data=z_grid)
            params_grp.create_dataset("X", data=x_mesh)
            params_grp.create_dataset("Z", data=z_mesh)

    elapsed = time.perf_counter() - t0
    print(f"CUDA:0 script executed in {elapsed:.3f} seconds")


if __name__ == "__main__":
    main()
