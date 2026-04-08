import argparse
from pathlib import Path
	
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
	
from c35_plot_dispatch_results import _renew_prediction_vs_actual
from utils.case import Case
from utils.dispatch import Dispatch


def _collect_single_day_profiles(
    param_fixed: dict,
    param_predicted: dict,
    param_adjustable: dict,
    day_to_plot: int,
    progress_every_hour: int = 6,
):
    dispatch = Dispatch(param_fixed, param_adjustable, param_predicted)
    num_d = int(param_fixed["Num_D"])
    if not (0 <= day_to_plot < num_d):
        raise ValueError(f"day_to_plot={day_to_plot} is out of range [0, {num_d - 1}]")

    n_ess = int(dispatch._cache["nESS"])
    e0 = np.asarray(dispatch._cache["E_0"], dtype=float).ravel()
    if e0.size == 1:
        e0 = np.repeat(e0.item(), n_ess)

    dispatch.model_init()
    res = dispatch.mpc(day=day_to_plot, E_0=e0, progress_every_t=progress_every_hour)

    num_t = int(param_fixed["Num_T"])
    mpc_day_res = {
        "p_C_traj": res["p_C_traj"].copy(),
        "p_D_traj": res["p_D_traj"].copy(),
        "pg_traj": res["pg_traj"].copy(),
        "time": np.arange(num_t),
    }

    mpc = param_fixed["mpc"]
    base_mva = float(mpc["baseMVA"])
    renew_cap = np.asarray(mpc["renew"][:, 1], dtype=float) / base_mva
    renew_actual_multiplier = np.asarray(param_predicted["P_R_set"], dtype=float)[np.arange(num_t), 0, day_to_plot]
    renew_traj = renew_cap[:, None] * renew_actual_multiplier[None, :]

    bus_pd = np.asarray(mpc["bus"][:, 2], dtype=float)
    base_total_load = np.sum(bus_pd) / base_mva
    load_actual_multiplier = np.asarray(param_predicted["P_L_set"], dtype=float)[np.arange(num_t), 0, day_to_plot]
    total_load_traj = base_total_load * load_actual_multiplier

    mpc_day_res["renew_traj"] = renew_traj
    mpc_day_res["total_load_traj"] = total_load_traj

    renew_pred, renew_actual = _renew_prediction_vs_actual(param_predicted, day_to_plot)
    return mpc_day_res, renew_pred, renew_actual, res


def _save_single_day_csv(mpc_day_res: dict, renew_pred: np.ndarray, renew_actual: np.ndarray, day: int, csv_dir: Path, res: dict) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    t = np.asarray(mpc_day_res["time"], dtype=int)

    df_gen = pd.DataFrame(
        np.asarray(mpc_day_res["pg_traj"], dtype=float).T,
        columns=[f"gen_{i + 1}" for i in range(np.asarray(mpc_day_res["pg_traj"]).shape[0])],
    )
    df_gen.insert(0, "hour", t)
    df_gen.to_csv(csv_dir / f"mpc_gen_day{day}.csv", index=False)

    df_ess_power = pd.DataFrame({"hour": t})
    p_c_traj = np.asarray(mpc_day_res["p_C_traj"], dtype=float)
    p_d_traj = np.asarray(mpc_day_res["p_D_traj"], dtype=float)
    for i in range(p_c_traj.shape[0]):
        df_ess_power[f"ess_{i + 1}_charge"] = p_c_traj[i, :]
        df_ess_power[f"ess_{i + 1}_discharge"] = p_d_traj[i, :]
    df_ess_power.to_csv(csv_dir / f"mpc_ess_day{day}.csv", index=False)

    df_renew = pd.DataFrame({"hour": t, "predicted": renew_pred, "actual": renew_actual})
    df_renew.to_csv(csv_dir / f"renew_pred_vs_actual_day{day}.csv", index=False)

    df_cost = pd.DataFrame(
        {
            "elec_cost": [float(res["elec_cost"])],
            "gen_cost": [float(res["gen_cost"])],
            "total_oper_cost": [float(res["elec_cost"] + res["gen_cost"])],
        }
    )
    df_cost.to_csv(csv_dir / f"cost_day{day}.csv", index=False)


def _plot_power_overview_publication(mpc_day_res: dict, day: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    time = np.asarray(mpc_day_res["time"], dtype=float)
    pg_traj = np.asarray(mpc_day_res["pg_traj"], dtype=float)
    renew_traj = np.asarray(mpc_day_res["renew_traj"], dtype=float)
    total_load_traj = np.asarray(mpc_day_res["total_load_traj"], dtype=float)
    p_c_traj = np.asarray(mpc_day_res["p_C_traj"], dtype=float)
    p_d_traj = np.asarray(mpc_day_res["p_D_traj"], dtype=float)

    total_gen = np.sum(pg_traj, axis=0)
    total_renew = np.sum(renew_traj, axis=0)
    total_charge = np.sum(p_c_traj, axis=0)
    total_discharge = np.sum(p_d_traj, axis=0)
    ess_net = total_discharge - total_charge
    y_min = min(np.min(total_load_traj), np.min(total_gen), np.min(total_renew), np.min(ess_net), 0.0)
    y_max = max(np.max(total_load_traj), np.max(total_gen), np.max(total_renew), np.max(ess_net), 0.0)
    y_margin_lower = max((y_max - y_min) * 0.06, 0.02)
    y_margin_upper = max((y_max - y_min) * 0.22, 0.20)

    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(time, total_load_traj, color="black", linewidth=2.4, label="Total load")
    ax.plot(time, total_gen, color="#1f77b4", linewidth=2.0, label="Total thermal generation")
    ax.plot(time, total_renew, color="#2ca02c", linewidth=2.0, linestyle="--", label="Total renewable generation")
    ax.plot(time, ess_net, color="#d62728", linewidth=2.0, linestyle="-.", label="Total ESS net output")
    ax.axhline(0.0, color="#666666", linewidth=0.9)

    ax.set_xlabel("Time (h)", fontsize=14)
    ax.set_ylabel("Power (p.u.)", fontsize=14)
    ax.set_xlim(float(np.min(time)), float(np.max(time)))
    ax.set_ylim(y_min - y_margin_lower, y_max + y_margin_upper)
    ax.tick_params(axis="both", which="major", labelsize=12, direction="in")
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.6, alpha=0.8)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=11)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    fig.tight_layout()
    fig.savefig(out_dir / f"mpc_power_overview_day{day}.pdf", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast plotting for a single dispatch day with publication-style overview figure.")
    parser.add_argument("--day", type=int, default=0, help="Which day to plot")
    parser.add_argument("--lambda-val", type=float, default=-0.175, help="Adjustable parameter lambda")
    parser.add_argument("--pi-val", type=float, default=0.198, help="Adjustable parameter pi")
    parser.add_argument("--progress-every-hour", type=int, default=6, help="Print intra-day MPC progress every N hours (<=0 to disable)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fig-dir", type=Path, default=Path("figure/dispatch_fast_publication"), help="Figure output directory")
    parser.add_argument("--csv-dir", type=Path, default=Path("data/result/dispatch_profiles_fast_publication"), help="CSV output directory")
    args = parser.parse_args()

    np.random.seed(args.seed)
    param_fixed, param_predicted, _ = Case.Num_T_24()
    param_adjustable = {"lambda": args.lambda_val, "pi": args.pi_val}

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.csv_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[run] lambda={param_adjustable['lambda']}, pi={param_adjustable['pi']}, day={args.day}",
        flush=True,
    )

    mpc_day_res, renew_pred, renew_actual, res = _collect_single_day_profiles(
        param_fixed=param_fixed,
        param_predicted=param_predicted,
        param_adjustable=param_adjustable,
        day_to_plot=args.day,
        progress_every_hour=args.progress_every_hour,
    )

    _plot_power_overview_publication(mpc_day_res, args.day, args.fig_dir)
    _save_single_day_csv(mpc_day_res, renew_pred, renew_actual, args.day, args.csv_dir, res)

    print(f"Saved figure to: {args.fig_dir / f'mpc_power_overview_day{args.day}.pdf'}")
    print(f"Saved csv to: {args.csv_dir}")


if __name__ == "__main__":
    main()
