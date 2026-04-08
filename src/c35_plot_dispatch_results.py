import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.case import Case
from utils.dispatch import Dispatch


def _renew_prediction_vs_actual(param_predicted: dict, day: int) -> tuple[np.ndarray, np.ndarray]:
    p_r_set = np.asarray(param_predicted["P_R_set"], dtype=float)
    pred_day_ahead = p_r_set[0, :, day].copy()
    actual_realized = p_r_set[np.arange(p_r_set.shape[0]), 0, day].copy()
    return pred_day_ahead, actual_realized


def _collect_profiles(
    param_fixed: dict,
    param_predicted: dict,
    param_adjustable: dict,
    day_to_plot: int,
    num_days: int | None,
    progress_every: int = 1,
    progress_every_hour: int = 6,
):
    dispatch = Dispatch(param_fixed, param_adjustable, param_predicted)

    total_num_d = int(param_fixed["Num_D"])
    num_d = total_num_d if num_days is None else min(int(num_days), total_num_d)
    n_ess = int(dispatch._cache["nESS"])
    n_pack = int(len(param_fixed["mpc"]["pack"]))
    num_t = int(param_fixed["Num_T"])

    e0 = np.asarray(dispatch._cache["E_0"], dtype=float).ravel()
    if e0.size == 1:
        e0 = np.repeat(e0.item(), n_ess)

    soh_ess_traj = np.zeros((num_d + 1, n_ess), dtype=float)
    soh_pack_traj = np.zeros((num_d + 1, n_pack), dtype=float)
    cost_oper_traj = np.zeros((num_d,), dtype=float)
    cost_pack_traj = np.zeros((num_d,), dtype=float)
    cost_co2_traj = np.zeros((num_d,), dtype=float)
    soh_ess_traj[0, :] = dispatch.param_changing["soh_ess"]
    soh_pack_traj[0, :] = dispatch.param_changing["soh_pack"]

    mpc_day_res = None
    start_ts = time.perf_counter()
    if num_d > 0:
        print(f"[progress] start lifecycle simulation: 0/{num_d} days", flush=True)

    for day in range(num_d):
        dispatch.model_init()
        res = dispatch.mpc(day=day, E_0=e0, progress_every_t=progress_every_hour)
        e0 = res["E_end"].copy()

        if day == day_to_plot:
            mpc_day_res = {
                "p_C_traj": res["p_C_traj"].copy(),
                "p_D_traj": res["p_D_traj"].copy(),
                "pg_traj": res["pg_traj"].copy(),
                "time": np.arange(num_t),
            }

        cost_oper_traj[day] = (
            (res["elec_cost"] + res["gen_cost"])
            * float(param_fixed["Multiples"])
            * float(param_fixed["mpc"]["baseMVA"])
            * 1e3
        )
        cost_co2_traj[day] = (
            res["co2_cost"]
            * float(param_fixed["Multiples"])
            * float(param_fixed["mpc"]["baseMVA"])
            * 1e3
        )
        cost_pack_traj[day] = (
            dispatch.aging(res["EFC"])
            * float(param_fixed["Cost_E"])
            * float(param_fixed["Num_Series"])
        )
        soh_ess_traj[day + 1, :] = dispatch.param_changing["soh_ess"]
        soh_pack_traj[day + 1, :] = dispatch.param_changing["soh_pack"]

        done = day + 1
        should_report = progress_every > 0 and (done == 1 or done == num_d or done % progress_every == 0)
        if should_report:
            elapsed_s = time.perf_counter() - start_ts
            avg_s_per_day = elapsed_s / done
            eta_s = avg_s_per_day * (num_d - done)
            print(
                f"[progress] day {done}/{num_d} ({done / num_d:.1%}) | "
                f"elapsed={elapsed_s:.1f}s avg={avg_s_per_day:.2f}s/day eta={eta_s:.1f}s",
                flush=True,
            )

    if mpc_day_res is None:
        raise ValueError(f"day_to_plot={day_to_plot} is out of range [0, {num_d - 1}]")

    mpc = param_fixed["mpc"]
    base_mva = float(mpc["baseMVA"])
    renew_cap = np.asarray(mpc["renew"][:, 1], dtype=float) / base_mva
    renew_actual_multiplier = np.asarray(param_predicted["P_R_set"], dtype=float)[np.arange(num_t), 0, day_to_plot]
    renew_traj = renew_cap[:, None] * renew_actual_multiplier[None, :]

    bus_pd = np.asarray(mpc["bus"][:, 2], dtype=float)  # MW
    base_total_load = np.sum(bus_pd) / base_mva               # p.u.
    load_actual_multiplier = np.asarray(param_predicted["P_L_set"], dtype=float)[np.arange(num_t), 0, day_to_plot]
    total_load_traj = base_total_load * load_actual_multiplier

    mpc_day_res["renew_traj"] = renew_traj
    mpc_day_res["total_load_traj"] = total_load_traj

    renew_pred, renew_actual = _renew_prediction_vs_actual(param_predicted, day_to_plot)
    recycle = (
        np.sum(
            (dispatch.param_changing["soh_pack"] - float(param_fixed["Min_SOH"]))
            / (1.0 - float(param_fixed["Min_SOH"]))
        )
        * float(param_fixed["Cost_E"])
        * float(param_fixed["Num_Series"])
        * 0.3
    )
    discount = (1.0 + float(param_fixed["IR"])) ** np.arange(num_d)
    total_obj = float(np.sum((cost_oper_traj + cost_co2_traj + cost_pack_traj) / discount) - recycle / ((1.0 + float(param_fixed["IR"])) ** num_d))
    summary = {
        "cost_pack_traj": cost_pack_traj,
        "cost_oper_traj": cost_oper_traj,
        "cost_co2_traj": cost_co2_traj,
        "recycle": float(recycle),
        "obj": total_obj,
    }
    return soh_ess_traj, soh_pack_traj, mpc_day_res, renew_pred, renew_actual, summary


def _plot_soh(
    soh_ess_main: np.ndarray,
    soh_pack_main: np.ndarray,
    soh_ess_base: np.ndarray,
    soh_pack_base: np.ndarray,
    out_dir: Path,
) -> None:
    days_main = np.arange(soh_ess_main.shape[0])
    days_base = np.arange(soh_ess_base.shape[0])

    plt.rcParams['font.family'] = 'Times New Roman' 
    plt.rcParams['pdf.fonttype'] = 42 
    plt.rcParams['ps.fonttype'] = 42
    fontsize_large = 14
    fontsize_small = 12

    fig, axes = plt.subplots(2, 1, figsize=(6, 5.6), sharex=False)
    ess_ymin = min(np.min(soh_ess_main), np.min(soh_ess_base))
    ess_ymax = max(np.max(soh_ess_main), np.max(soh_ess_base))
    ess_margin = max((ess_ymax - ess_ymin) * 0.05, 1e-4)
    ess_cases = [
        (axes[0], days_main, soh_ess_main, "λ=-0.175, π=0.198"),
        (axes[1], days_base, soh_ess_base, "λ=0, π=0"),
    ]
    for ax, days, soh_ess, title in ess_cases:
        for i in range(soh_ess.shape[1]):
            ax.plot(days * 92, soh_ess[:, i], linewidth=1.8, label=f"ESS-{i + 1}")
        ax.set_ylabel("SOH", fontsize=fontsize_large, labelpad=15)
        ax.tick_params(axis='both', which='major', labelsize=fontsize_small)
        ax.grid(alpha=0.3)
        ax.set_ylim(ess_ymin - ess_margin, ess_ymax + ess_margin)
        ax.text(
            0.98,
            0.92,
            title,
            transform=ax.transAxes,
            fontsize=fontsize_small,
            fontfamily=plt.rcParams['font.family'],
            ha="right",
            va="top",
        )
    axes[0].legend(loc='lower left', fontsize=fontsize_small)
    axes[1].set_xlabel("Day", fontsize=fontsize_large, labelpad=8)
    fig.tight_layout()
    fig.savefig(out_dir / "soh_ess.pdf", dpi=600, bbox_inches='tight')
    plt.close(fig)

    def _pack_stats(soh_pack: np.ndarray):
        return (
            np.min(soh_pack, axis=1),
            np.quantile(soh_pack, 0.1, axis=1),
            np.mean(soh_pack, axis=1),
            np.quantile(soh_pack, 0.9, axis=1),
            np.max(soh_pack, axis=1),
        )

    pack_stats_main = _pack_stats(soh_pack_main)
    pack_stats_base = _pack_stats(soh_pack_base)
    pack_ymin = min(np.min(pack_stats_main[0]), np.min(pack_stats_base[0]))
    pack_ymax = max(np.max(pack_stats_main[-1]), np.max(pack_stats_base[-1]))
    pack_margin = max((pack_ymax - pack_ymin) * 0.05, 1e-4)

    fig, axes = plt.subplots(2, 1, figsize=(6, 5.6), sharex=False)
    pack_cases = [
        (axes[0], days_main, pack_stats_main, "λ=-0.175, π=0.198"),
        (axes[1], days_base, pack_stats_base, "λ=0, π=0"),
    ]
    for ax, days, stats, title in pack_cases:
        pack_min, pack_p10, pack_mean, pack_p90, pack_max = stats
        ax.plot(days * 92, pack_mean, linewidth=2.0, color="#1f77b4", label="Average")
        ax.plot(days * 92, pack_p10, linewidth=1.2, linestyle="--", color="#2ca02c", label="10%")
        ax.plot(days * 92, pack_p90, linewidth=1.2, linestyle="--", color="#ff7f0e", label="90%")
        ax.fill_between(days * 92, pack_min, pack_max, alpha=0.15, color="#999999", label="0%-100%")
        ax.set_ylabel("SOH", fontsize=fontsize_large, labelpad=15)
        ax.tick_params(axis='both', which='major', labelsize=fontsize_small)
        ax.grid(alpha=0.3)
        ax.set_ylim(pack_ymin - pack_margin, pack_ymax + pack_margin)
        ax.text(
            0.98,
            0.92,
            title,
            transform=ax.transAxes,
            fontsize=fontsize_small,
            fontfamily=plt.rcParams['font.family'],
            ha="right",
            va="top",
        )
    axes[0].legend(loc='lower left', fontsize=fontsize_small)
    axes[1].set_xlabel("Day", fontsize=fontsize_large, labelpad=8)
    fig.tight_layout()
    fig.savefig(out_dir / "soh_trajectory.pdf", dpi=600, bbox_inches='tight')
    plt.close(fig)


def _plot_single_day_mpc(mpc_day_res: dict, renew_pred: np.ndarray, renew_actual: np.ndarray, day: int, out_dir: Path) -> None:
    time = mpc_day_res["time"]
    pg_traj = np.asarray(mpc_day_res["pg_traj"], dtype=float)
    p_c_traj = np.asarray(mpc_day_res["p_C_traj"], dtype=float)
    p_d_traj = np.asarray(mpc_day_res["p_D_traj"], dtype=float)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i in range(pg_traj.shape[0]):
        ax.plot(time, pg_traj[i, :], linewidth=1.8, label=f"Gen-{i + 1}")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Power (p.u.)")
    ax.set_title(f"Generator Dispatch Curves (day={day})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"mpc_gen_day{day}.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i in range(p_c_traj.shape[0]):
        ax.plot(time, p_d_traj[i, :], linewidth=1.5, label=f"ESS-{i + 1} dis")
        ax.plot(time, -p_c_traj[i, :], linewidth=1.5, linestyle="--", label=f"ESS-{i + 1} chg")
    ax.axhline(0.0, color="#444444", linewidth=1.0)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Power (p.u.)")
    ax.set_title(f"ESS Charge/Discharge Curves (day={day})")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"mpc_ess_day{day}.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(time, renew_pred, linewidth=2.0, label="Predicted (day-ahead)")
    ax.plot(time, renew_actual, linewidth=2.0, linestyle="--", label="Actual (realized)")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Renewable Multiplier")
    ax.set_title(f"Renewable Prediction vs Actual (day={day})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"renew_pred_vs_actual_day{day}.png", dpi=220)
    plt.close(fig)

    renew_traj = np.asarray(mpc_day_res["renew_traj"], dtype=float)
    total_load_traj = np.asarray(mpc_day_res["total_load_traj"], dtype=float)

    fig, ax = plt.subplots(figsize=(11, 5))
    for i in range(pg_traj.shape[0]):
        ax.plot(time, pg_traj[i, :], linewidth=1.6, label=f"Gen-{i + 1}")
    for i in range(renew_traj.shape[0]):
        ax.plot(time, renew_traj[i, :], linewidth=1.6, linestyle="-.", label=f"Renew-{i + 1}")
    for i in range(p_c_traj.shape[0]):
        ax.plot(time, -p_c_traj[i, :], linewidth=1.2, linestyle=":", label=f"Charge-{i + 1}")
        ax.plot(time, p_d_traj[i, :], linewidth=1.2, linestyle="--", label=f"Discharge-{i + 1}")
    ax.plot(time, total_load_traj, linewidth=2.4, color="black", label="Total load")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Power (p.u.)")
    ax.set_title(f"MPC Power Curves (day={day})")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"mpc_power_overview_day{day}.png", dpi=220)
    plt.close(fig)


def _plot_cumulative_cost(cost_pack_traj: np.ndarray, cost_oper_traj: np.ndarray, out_dir: Path) -> None:
    days = np.arange(1, cost_pack_traj.size + 1, dtype=int)
    cum_pack = np.cumsum(np.asarray(cost_pack_traj, dtype=float))
    cum_oper = np.cumsum(np.asarray(cost_oper_traj, dtype=float))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(days, cum_pack, linewidth=2.0, label="Cumulative pack replacement cost")
    ax.plot(days, cum_oper, linewidth=2.0, label="Cumulative operation cost")
    ax.set_xlabel("Day")
    ax.set_ylabel("Cost ($)")
    ax.set_title("Cumulative Cost Trajectory")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "cumulative_cost_vs_day.png", dpi=220)
    plt.close(fig)


def _save_csv(
    soh_ess: np.ndarray,
    soh_pack: np.ndarray,
    mpc_day_res: dict,
    renew_pred: np.ndarray,
    renew_actual: np.ndarray,
    cost_pack_traj: np.ndarray,
    cost_oper_traj: np.ndarray,
    day: int,
    csv_dir: Path,
) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)

    days = np.arange(soh_ess.shape[0])
    df_ess = pd.DataFrame(soh_ess, columns=[f"ess_{i + 1}" for i in range(soh_ess.shape[1])])
    df_ess.insert(0, "day", days)
    df_ess.to_csv(csv_dir / "soh_ess_traj.csv", index=False)

    df_pack = pd.DataFrame(
        {
            "day": days,
            "pack_min": np.min(soh_pack, axis=1),
            "pack_p10": np.quantile(soh_pack, 0.1, axis=1),
            "pack_mean": np.mean(soh_pack, axis=1),
            "pack_p90": np.quantile(soh_pack, 0.9, axis=1),
            "pack_max": np.max(soh_pack, axis=1),
        }
    )
    df_pack.to_csv(csv_dir / "soh_pack_summary.csv", index=False)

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
            "day": np.arange(1, cost_pack_traj.size + 1, dtype=int),
            "cost_pack": np.asarray(cost_pack_traj, dtype=float),
            "cost_oper": np.asarray(cost_oper_traj, dtype=float),
            "cum_cost_pack": np.cumsum(np.asarray(cost_pack_traj, dtype=float)),
            "cum_cost_oper": np.cumsum(np.asarray(cost_oper_traj, dtype=float)),
        }
    )
    df_cost.to_csv(csv_dir / "cost_traj.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dispatch result figures.")
    # parser.add_argument("--lambda-val", type=float, default=-0.051, help="Adjustable parameter lambda")
    # parser.add_argument("--pi-val", type=float, default=0.057, help="Adjustable parameter pi")
    # parser.add_argument("--lambda-val", type=float, default=-0.1, help="Adjustable parameter lambda")
    # parser.add_argument("--pi-val", type=float, default=0.1, help="Adjustable parameter pi")
    parser.add_argument("--lambda-val", type=float, default=-0.175, help="Adjustable parameter lambda")
    parser.add_argument("--pi-val", type=float, default=0.198, help="Adjustable parameter pi")
    parser.add_argument("--day", type=int, default=0, help="Which day to plot MPC curves")
    parser.add_argument("--num-days", type=int, default=None, help="Number of lifecycle days to simulate (default: full Num_D)")
    parser.add_argument("--progress-every", type=int, default=5, help="Print progress every N days (<=0 to disable)")
    parser.add_argument("--progress-every-hour", type=int, default=6, help="Print intra-day MPC progress every N hours (<=0 to disable)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fig-dir", type=Path, default=Path("figure/dispatch"), help="Figure output directory")
    parser.add_argument("--csv-dir", type=Path, default=Path("data/result/dispatch_profiles"), help="CSV output directory")
    args = parser.parse_args()

    np.random.seed(args.seed)
    param_fixed, param_predicted, _ = Case.Num_T_24()
    param_adjustable = {"lambda": args.lambda_val, "pi": args.pi_val}

    args.fig_dir.mkdir(parents=True, exist_ok=True)

    soh_ess, soh_pack, mpc_day_res, renew_pred, renew_actual, summary_main = _collect_profiles(
        param_fixed=param_fixed,
        param_predicted=param_predicted,
        param_adjustable=param_adjustable,
        day_to_plot=args.day,
        num_days=args.num_days,
        progress_every=args.progress_every,
        progress_every_hour=args.progress_every_hour,
    )
    baseline_adjustable = {"lambda": 0.0, "pi": 0.0}
    soh_ess_base, soh_pack_base, _, _, _, summary_base = _collect_profiles(
        param_fixed=param_fixed,
        param_predicted=param_predicted,
        param_adjustable=baseline_adjustable,
        day_to_plot=args.day,
        num_days=args.num_days,
        progress_every=args.progress_every,
        progress_every_hour=args.progress_every_hour,
    )

    _plot_soh(soh_ess, soh_pack, soh_ess_base, soh_pack_base, args.fig_dir)
    _plot_single_day_mpc(mpc_day_res, renew_pred, renew_actual, args.day, args.fig_dir)
    _plot_cumulative_cost(summary_main["cost_pack_traj"], summary_main["cost_oper_traj"], args.fig_dir)
    _save_csv(
        soh_ess,
        soh_pack,
        mpc_day_res,
        renew_pred,
        renew_actual,
        summary_main["cost_pack_traj"],
        summary_main["cost_oper_traj"],
        args.day,
        args.csv_dir,
    )

    print(
        f"Objective for lambda={param_adjustable['lambda']:.6g}, pi={param_adjustable['pi']:.6g}: "
        f"{summary_main['obj']:.6f}"
    )
    print(
        f"Objective for lambda={baseline_adjustable['lambda']:.6g}, pi={baseline_adjustable['pi']:.6g}: "
        f"{summary_base['obj']:.6f}"
    )
    print(f"Saved figures to: {args.fig_dir}")
    print(f"Saved csv to: {args.csv_dir}")


if __name__ == "__main__":
    main()
