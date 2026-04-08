import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator, ScalarFormatter
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "stix"

FONTSIZE_LARGE = 14
FONTSIZE_SMALL = 12
OBJ_SCALE = 1e7
DEFAULT_LAMBDA_BOUNDS = (-0.3, 0.0)
X1_BOUNDS = (0.0, 0.3)
PLANE_FIGSIZE = (5.8, 2.5)
PLANE_OBJ_RANGE = (1.700e7, 1.760e7)


@dataclass(frozen=True)
class SurfaceData:
    lambda_vals: np.ndarray
    pi_vals: np.ndarray
    obj_vals: np.ndarray
    gp: GaussianProcessRegressor
    lambda_grid: np.ndarray
    pi_grid: np.ndarray
    lambda_mesh: np.ndarray
    pi_mesh: np.ndarray
    feasible_mask: np.ndarray
    obj_mesh: np.ndarray
    std_mesh: np.ndarray
    norm: Normalize
    obj_min: float
    obj_max: float


def _build_sci_formatter() -> ScalarFormatter:
    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    return formatter


def _scaled_obj_formatter() -> FuncFormatter:
    return FuncFormatter(lambda value, pos: f"{value / OBJ_SCALE:.2f}")


def _scaled_obj_formatter_precise(decimals: int = 3) -> FuncFormatter:
    return FuncFormatter(lambda value, pos: f"{value / OBJ_SCALE:.{decimals}f}")


def load_and_transform(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = {"col_0", "col_1", "obj"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_cols)}")

    df = df.copy()
    df["lambda"] = df["col_0"]
    df["pi"] = df["col_1"] - df["col_0"]
    return df


def remove_top_outliers(df: pd.DataFrame, n_outliers: int = 0) -> pd.DataFrame:
    if n_outliers <= 0 or len(df) <= n_outliers:
        return df.copy()
    return df.nsmallest(len(df) - n_outliers, "obj").copy()


def fit_gaussian_process_surface(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> GaussianProcessRegressor:
    train_xy = np.column_stack([x, y])
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e3))
        * RBF(length_scale=[0.02, 0.04], length_scale_bounds=(1e-3, 1e1))
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e0))
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=8,
        random_state=42,
    )
    gp.fit(train_xy, z)
    return gp


def evaluate_gaussian_process_surface(
    x: np.ndarray,
    y: np.ndarray,
    gp: GaussianProcessRegressor,
) -> np.ndarray:
    pred_xy = np.column_stack([x.ravel(), y.ravel()])
    z_pred = gp.predict(pred_xy)
    return z_pred.reshape(x.shape)


def evaluate_gaussian_process_std(
    x: np.ndarray,
    y: np.ndarray,
    gp: GaussianProcessRegressor,
) -> np.ndarray:
    pred_xy = np.column_stack([x.ravel(), y.ravel()])
    _, z_std = gp.predict(pred_xy, return_std=True)
    return z_std.reshape(x.shape)


def compute_plot_bounds(lambda_vals: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    lambda_min = min(DEFAULT_LAMBDA_BOUNDS[0], float(np.min(lambda_vals)))
    lambda_max = max(DEFAULT_LAMBDA_BOUNDS[1], float(np.max(lambda_vals)))
    lambda_bounds = (lambda_min, lambda_max)
    pi_bounds = (-lambda_max + X1_BOUNDS[0], -lambda_min + X1_BOUNDS[1])
    return lambda_bounds, pi_bounds


def build_surface_data(df: pd.DataFrame, grid_size: int) -> SurfaceData:
    lambda_vals = df["lambda"].to_numpy(dtype=float)
    pi_vals = df["pi"].to_numpy(dtype=float)
    obj_vals = df["obj"].to_numpy(dtype=float)

    gp = fit_gaussian_process_surface(lambda_vals, pi_vals, obj_vals)
    lambda_bounds, pi_bounds = compute_plot_bounds(lambda_vals)
    lambda_grid = np.linspace(*lambda_bounds, grid_size)
    pi_grid = np.linspace(*pi_bounds, grid_size)
    lambda_mesh, pi_mesh = np.meshgrid(lambda_grid, pi_grid)

    x1_mesh = lambda_mesh + pi_mesh
    feasible_mask = (x1_mesh >= X1_BOUNDS[0]) & (x1_mesh <= X1_BOUNDS[1])

    obj_mesh = evaluate_gaussian_process_surface(lambda_mesh, pi_mesh, gp)
    std_mesh = evaluate_gaussian_process_std(lambda_mesh, pi_mesh, gp)
    obj_min = float(np.min(obj_vals))
    obj_max = float(np.max(obj_vals))

    return SurfaceData(
        lambda_vals=lambda_vals,
        pi_vals=pi_vals,
        obj_vals=obj_vals,
        gp=gp,
        lambda_grid=lambda_grid,
        pi_grid=pi_grid,
        lambda_mesh=lambda_mesh,
        pi_mesh=pi_mesh,
        feasible_mask=feasible_mask,
        obj_mesh=obj_mesh,
        std_mesh=std_mesh,
        norm=Normalize(vmin=obj_min, vmax=obj_max),
        obj_min=obj_min,
        obj_max=obj_max,
    )


def _plot_feasible_boundaries(ax, lambda_grid: np.ndarray) -> None:
    feasible_pi_lower = -lambda_grid + X1_BOUNDS[0]
    feasible_pi_upper = -lambda_grid + X1_BOUNDS[1]
    ax.plot(lambda_grid, feasible_pi_lower, linestyle="--", linewidth=1.2, color="black", alpha=0.8)
    ax.plot(lambda_grid, feasible_pi_upper, linestyle="--", linewidth=1.2, color="black", alpha=0.8)
    ax.fill_between(
        lambda_grid,
        feasible_pi_lower,
        feasible_pi_upper,
        color="black",
        alpha=0.05,
    )


def plot_surface(
    surface_data: SurfaceData,
    output_path: Path,
    show: bool = False,
) -> None:
    lambda_vals = surface_data.lambda_vals
    pi_vals = surface_data.pi_vals
    obj_vals = surface_data.obj_vals
    lambda_grid = surface_data.lambda_grid
    pi_grid = surface_data.pi_grid
    lambda_mesh = surface_data.lambda_mesh
    pi_mesh = surface_data.pi_mesh
    obj_mesh = np.where(surface_data.feasible_mask, surface_data.obj_mesh, np.nan)
    cmap = cm.viridis
    norm = surface_data.norm
    obj_min, obj_max = surface_data.obj_min, surface_data.obj_max
    z_offset = obj_min - 0.03 * (obj_max - obj_min)

    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_subplot(111, projection="3d")

    scatter = ax.scatter(
        lambda_vals,
        pi_vals,
        obj_vals,
        c=obj_vals,
        cmap=cmap,
        norm=norm,
        s=34,
        alpha=0.92,
        depthshade=True,
        edgecolors="black",
        linewidths=0.25,
        label="BO samples",
    )

    ax.plot_surface(
        lambda_mesh,
        pi_mesh,
        obj_mesh,
        cmap=cmap,
        norm=norm,
        linewidth=0,
        antialiased=True,
        alpha=0.5,
        rcount=120,
        ccount=120,
        rasterized=True,
    )

    contour_levels = np.linspace(obj_min, obj_max, 10)
    ax.contour(
        lambda_mesh,
        pi_mesh,
        np.where(surface_data.feasible_mask, surface_data.obj_mesh, z_offset),
        levels=contour_levels,
        zdir="z",
        offset=z_offset,
        cmap=cmap,
        linewidths=0.8,
    )

    cbar = fig.colorbar(scatter, ax=ax, shrink=0.72, pad=0.08)
    cbar.formatter = _scaled_obj_formatter()
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=FONTSIZE_SMALL)

    ax.set_xlabel(r"$\lambda$", fontsize=FONTSIZE_LARGE, labelpad=10)
    ax.set_ylabel(r"$\pi$", fontsize=FONTSIZE_LARGE, labelpad=10)
    ax.set_zlabel("")
    ax.tick_params(axis="both", which="major", labelsize=FONTSIZE_SMALL)
    ax.zaxis.set_tick_params(labelsize=FONTSIZE_SMALL)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.zaxis.set_major_formatter(_scaled_obj_formatter())
    ax.view_init(elev=24, azim=-138)

    lambda_min, lambda_max = lambda_grid.min(), lambda_grid.max()
    pi_min, pi_max = pi_grid.min(), pi_grid.max()
    ax.set_xlim(lambda_min, lambda_max)
    ax.set_ylim(pi_min, pi_max)
    ax.set_zlim(z_offset, obj_max + 0.03 * (obj_max - obj_min))
    ax.set_box_aspect((lambda_max - lambda_min, pi_max - pi_min, 0.75 * (obj_max - z_offset) / OBJ_SCALE))
    ax.grid(True, alpha=0.3)
    ax.xaxis.pane.set_alpha(0.08)
    ax.yaxis.pane.set_alpha(0.08)
    ax.zaxis.pane.set_alpha(0.08)
    ax.text2D(
        -0.10,
        0.54,
        r"Objective Value ($10^7$ \$)",
        transform=ax.transAxes,
        rotation=90,
        va="center",
        ha="center",
        fontsize=FONTSIZE_LARGE,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.02, right=0.88, bottom=0.03, top=0.99)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    print(f"Saved figure to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_uncertainty_plane(
    surface_data: SurfaceData,
    output_path: Path,
    show: bool = False,
) -> None:
    lambda_vals = surface_data.lambda_vals
    pi_vals = surface_data.pi_vals
    lambda_grid = surface_data.lambda_grid
    lambda_mesh = surface_data.lambda_mesh
    pi_mesh = surface_data.pi_mesh
    std_masked = np.ma.masked_where(~surface_data.feasible_mask, surface_data.std_mesh)

    fig, ax = plt.subplots(figsize=(6, 4.5))

    ax.contourf(
        lambda_mesh,
        pi_mesh,
        std_masked,
        levels=24,
        cmap="magma",
        alpha=0.85,
    )
    ax.contour(
        lambda_mesh,
        pi_mesh,
        std_masked,
        levels=10,
        colors="white",
        linewidths=0.45,
        alpha=0.55,
    )

    ax.scatter(
        lambda_vals,
        pi_vals,
        s=26,
        color="#1f77b4",
        edgecolors="black",
        linewidths=0.25,
    )

    cbar = fig.colorbar(ax.collections[0], ax=ax, pad=0.02)
    cbar.set_label("GP std", fontsize=FONTSIZE_LARGE)
    cbar.formatter = _build_sci_formatter()
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=FONTSIZE_SMALL)
    cbar.ax.yaxis.get_offset_text().set_size(FONTSIZE_SMALL)

    ax.set_xlabel(r"$\lambda$", fontsize=FONTSIZE_LARGE)
    ax.set_ylabel(r"$\pi$", fontsize=FONTSIZE_LARGE)
    ax.tick_params(axis="both", which="major", labelsize=FONTSIZE_SMALL)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlim(lambda_grid.min(), lambda_grid.max())
    ax.set_ylim(surface_data.pi_grid.min(), surface_data.pi_grid.max())
    ax.grid(True, alpha=0.3)

    _plot_feasible_boundaries(ax, lambda_grid)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    print(f"Saved uncertainty figure to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_plane(
    surface_data: SurfaceData,
    output_path: Path,
    show: bool = False,
) -> None:
    lambda_vals = surface_data.lambda_vals
    pi_vals = surface_data.pi_vals
    obj_vals = surface_data.obj_vals
    lambda_grid = surface_data.lambda_grid
    lambda_mesh = surface_data.lambda_mesh
    pi_mesh = surface_data.pi_mesh
    cmap = cm.viridis
    plane_vmin, plane_vmax = PLANE_OBJ_RANGE
    norm = Normalize(vmin=plane_vmin, vmax=plane_vmax, clip=False)
    obj_masked = np.ma.masked_where(~surface_data.feasible_mask, surface_data.obj_mesh)

    fig, ax = plt.subplots(figsize=PLANE_FIGSIZE)

    mesh = ax.pcolormesh(
        lambda_mesh,
        pi_mesh,
        obj_masked,
        cmap=cmap,
        norm=norm,
        shading="gouraud",
        rasterized=True,
    )
    ax.contour(
        lambda_mesh,
        pi_mesh,
        np.ma.masked_outside(obj_masked, plane_vmin, plane_vmax),
        levels=np.linspace(plane_vmin, plane_vmax, 9),
        colors="white",
        linewidths=0.5,
        alpha=0.55,
    )

    ax.scatter(
        lambda_vals,
        pi_vals,
        c=obj_vals,
        cmap=cmap,
        norm=norm,
        s=28,
        edgecolors="black",
        linewidths=0.35,
        zorder=3,
    )

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05, aspect=28)
    cbar.set_label(r"Objective value ($\times 10^7$ \$)", fontsize=FONTSIZE_LARGE)
    cbar.set_ticks(np.linspace(plane_vmin, plane_vmax, 5))
    cbar.formatter = _scaled_obj_formatter_precise(decimals=3)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=FONTSIZE_SMALL)

    ax.set_xlabel(r"$\lambda$ (\$/kWh)", fontsize=FONTSIZE_LARGE)
    ax.set_ylabel(r"$\pi$ (\$/kWh)", fontsize=FONTSIZE_LARGE)
    ax.tick_params(axis="both", which="major", labelsize=FONTSIZE_SMALL)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlim(lambda_grid.min(), lambda_grid.max())
    ax.set_ylim(surface_data.pi_grid.min(), surface_data.pi_grid.max())
    ax.grid(True, alpha=0.3)

    _plot_feasible_boundaries(ax, lambda_grid)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    print(f"Saved plane figure to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot a 3D BO sample cloud and a Gaussian-process fitted surface in (lambda, pi, obj)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/result/improved_bo_history.csv"),
        help="Path to the BO history CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figure/bo_surface_lambda_pi_obj.pdf"),
        help="Output figure path.",
    )
    parser.add_argument(
        "--plane-out",
        type=Path,
        default=Path("figure/bo_plane_lambda_pi_obj.pdf"),
        help="Output path for the 2D lambda-pi plot.",
    )
    parser.add_argument(
        "--std-out",
        type=Path,
        default=Path("figure/bo_plane_lambda_pi_std.png"),
        help="Output path for the 2D GP uncertainty plot.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=160,
        help="Grid resolution for the fitted surface.",
    )
    parser.add_argument(
        "--drop-top-outliers",
        type=int,
        default=3,
        help="Number of highest-obj points to remove before plotting.",
    )
    parser.add_argument("--show", action="store_true", help="Show the interactive plot window.")
    args = parser.parse_args()

    df = load_and_transform(args.csv)
    df = remove_top_outliers(df)
    surface_data = build_surface_data(df=df, grid_size=args.grid_size)
    plot_surface(surface_data=surface_data, output_path=args.out, show=args.show)
    plot_plane(surface_data=surface_data, output_path=args.plane_out, show=args.show)
    plot_uncertainty_plane(surface_data=surface_data, output_path=args.std_out, show=args.show)


if __name__ == "__main__":
    main()
