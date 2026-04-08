import numpy as np
import pandas as pd
import time
from pathlib import Path

from typing import Any, Tuple, cast
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.stats import norm


@dataclass
class BOResult:
    best_x: np.ndarray
    best_y: float
    history: pd.DataFrame


class BayesianOptimization:
    """
    Bayesian Optimization (BO) class following the style of pso.py.

    - Surrogate: Gaussian Process with Matern 5/2 kernel (nu=2.5)
    - Acquisition: Expected Improvement (EI)
    """

    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        n_dimensions: int,
        bounds: List[Tuple[float, float]],
        n_init: int = 8,
        max_iter: int = 50,
        xi: float = 0.01,
        noise_level: float = 1e-6,
        n_candidates: int = 4096,
        random_state: Optional[int] = None,
        history_directory: str = "data/result/bo_history.csv",
        verbose: bool = True,
        progress_precision: int = 6,
        resume_from_history: bool = False,
        max_time_seconds: Optional[float] = None,
    ):
        """
        Parameters
        ----------
        objective_func : callable
            f(x) -> scalar cost (minimize).

        bounds : [(min,max), ...]
            Search box.

        n_init : int
            Number of random initial evaluations.

        xi : float
            EI exploration parameter (paper uses xi >= 0).

        n_candidates : int
            Number of random candidate points for maximizing EI (simple + robust).
        """
        self.objective_func = objective_func
        self.n_dimensions = int(n_dimensions)
        self.bounds = np.asarray(bounds, dtype=float)
        assert self.bounds.shape == (self.n_dimensions, 2)

        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.xi = float(xi)
        self.noise_level = float(noise_level)
        self.n_candidates = int(n_candidates)

        self.rng = np.random.default_rng(random_state)
        self.history_directory = history_directory
        self.verbose = bool(verbose)
        self.progress_precision = int(progress_precision)
        self.resume_from_history = bool(resume_from_history)
        self.max_time_seconds = (
            float(max_time_seconds) if max_time_seconds is not None else None
        )
        self._run_start = time.perf_counter()

        # Storage
        self.X = np.empty((0, self.n_dimensions), dtype=float)
        self.y = np.empty((0,), dtype=float)
        self._loaded_from_history = False

        # GP model (Constant * Matern(5/2) + White noise)
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(self.n_dimensions), length_scale_bounds=(1e-3, 1e3), nu=2.5)
            + WhiteKernel(noise_level=self.noise_level, noise_level_bounds=(1e-12, 1e-1))
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=random_state,
        )

        # Init: random points or resume from existing history
        if self.resume_from_history and self._load_history_if_available():
            self._loaded_from_history = True
        else:
            self._initialize()

    def _sample_uniform(self, n: int) -> np.ndarray:
        low = self.bounds[:, 0]
        high = self.bounds[:, 1]
        return self.rng.uniform(low=low, high=high, size=(n, self.n_dimensions))

    def _time_limit_reached(self) -> bool:
        if self.max_time_seconds is None:
            return False
        return (time.perf_counter() - self._run_start) >= self.max_time_seconds

    def _clip_to_bounds(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.bounds[:, 0], self.bounds[:, 1])

    def _initialize(self):
        X0 = self._sample_uniform(self.n_init)
        t0 = time.perf_counter()
        for i, x in enumerate(X0, start=1):
            if self._time_limit_reached():
                if self.verbose:
                    print(
                        f"[BO][Init] time limit reached ({self.max_time_seconds:.2f}s), "
                        f"stop initialization at {i-1}/{self.n_init}."
                    )
                break
            eval_t0 = time.perf_counter()
            y = float(self.objective_func(x))
            self.X = np.vstack([self.X, x.reshape(1, -1)])
            self.y = np.concatenate([self.y, np.array([y], dtype=float)])
            self._save_history()

            if self.verbose:
                elapsed = time.perf_counter() - t0
                avg = elapsed / i
                eta = avg * (self.n_init - i)
                x_str = np.array2string(x, precision=self.progress_precision, suppress_small=True)
                print(
                    f"[BO][Init {i}/{self.n_init}] "
                    f"x={x_str} y={y:.6f} "
                    f"eval={time.perf_counter() - eval_t0:.2f}s "
                    f"elapsed={elapsed:.2f}s eta={eta:.2f}s"
                )

    def _load_history_if_available(self) -> bool:
        p = Path(self.history_directory)
        if not p.exists():
            return False

        df = pd.read_csv(p)
        cols = [f"col_{i}" for i in range(self.n_dimensions)]
        required = cols + ["obj"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            if self.verbose:
                print(
                    f"[BO] history exists but missing columns {missing}; "
                    f"fallback to fresh initialization."
                )
            return False

        X_loaded = df[cols].to_numpy(dtype=float)
        y_loaded = df["obj"].to_numpy(dtype=float)
        if X_loaded.shape[0] == 0:
            return False

        self.X = X_loaded
        self.y = y_loaded
        self.history = df.copy()

        if self.verbose:
            print(
                f"[BO] resumed from history: {self.history_directory} | "
                f"samples={self.X.shape[0]}"
            )
        return True

    def _fit_gp(self):
        self.gp.fit(self.X, self.y)

    def _gp_predict_mean_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pred: Any = self.gp.predict(X, return_std=True)  # runtime is (mu, std) in sklearn
        if isinstance(pred, tuple):
            # Some stubs allow (mu, std) or (mu, std, cov); we only need first two
            mu = np.asarray(pred[0], dtype=float)
            std = np.asarray(pred[1], dtype=float)
            return mu, std
        # Fallback if stub thinks it can return only mu (shouldn't happen with return_std=True)
        mu = np.asarray(pred, dtype=float)
        std = np.full_like(mu, 1e-6, dtype=float)
        return mu, std
    
    def _expected_improvement(self, Xcand: np.ndarray) -> np.ndarray:
        """
        EI for minimization:
        EI(x) = (y_min - mu(x) - xi)*Phi(Z) + sigma(x)*phi(Z), if sigma>0 else 0
        Z = (y_min - mu(x) - xi)/sigma(x)
        """
        mu, std = self._gp_predict_mean_std(Xcand)
        std = np.maximum(std, 1e-12)

        y_min = np.min(self.y)
        imp = y_min - mu - self.xi
        Z = imp / std

        ei = imp * norm.cdf(Z) + std * norm.pdf(Z)
        ei[std <= 1e-12] = 0.0
        return ei

    def _propose_next(self) -> np.ndarray:
        """
        Maximize EI over random candidates (simple, dependency-light).
        You can later replace this with gradient-based optimization if you want.
        """
        Xcand = self._sample_uniform(self.n_candidates)
        Xcand = self._clip_to_bounds(Xcand)

        ei = self._expected_improvement(Xcand)
        x_next = Xcand[int(np.argmax(ei))]
        return x_next

    def _save_history(self):
        cols = [f"col_{i}" for i in range(self.n_dimensions)]
        df = pd.DataFrame(self.X, columns=cols)
        df["obj"] = self.y
        df.to_csv(self.history_directory, index=False)
        self.history = df

    def optimize(self) -> BOResult:
        """
        BO main loop:
        fit GP -> maximize EI -> evaluate -> append -> repeat
        """
        if self.y.size == 0:
            x0 = self._sample_uniform(1)[0]
            y0 = float(self.objective_func(x0))
            self.X = np.vstack([self.X, x0.reshape(1, -1)])
            self.y = np.concatenate([self.y, np.array([y0], dtype=float)])
            self._save_history()
            if self.verbose:
                print("[BO] initialized with one sample due to empty history/state.")

        completed_iter = max(0, self.X.shape[0] - self.n_init)
        remaining_iter = self.max_iter
        if self._loaded_from_history:
            remaining_iter = max(0, self.max_iter - completed_iter)

        if self.verbose:
            mode = "resume" if self._loaded_from_history else "fresh"
            print(
                f"[BO] start optimization ({mode}) | init={self.n_init} "
                f"target_iter={self.max_iter} remaining_iter={remaining_iter} "
                f"dim={self.n_dimensions}"
            )

        if remaining_iter == 0:
            best_idx = int(np.argmin(self.y))
            if self.verbose:
                print("[BO] no remaining iterations. Returning current best result.")
            return BOResult(
                best_x=self.X[best_idx].copy(),
                best_y=float(self.y[best_idx]),
                history=self.history.copy(),
            )

        t0 = time.perf_counter()
        for it in range(remaining_iter):
            if self._time_limit_reached():
                if self.verbose:
                    print(
                        f"[BO] time limit reached ({self.max_time_seconds:.2f}s). "
                        "Early stop."
                    )
                break
            iter_idx = it + 1
            global_iter = completed_iter + iter_idx
            iter_t0 = time.perf_counter()
            if self.verbose:
                print(f"[BO][Iter {global_iter}/{self.max_iter}] fitting GP...")

            # 1) fit surrogate
            self._fit_gp()

            # 2) pick next point by EI
            if self.verbose:
                print(f"[BO][Iter {global_iter}/{self.max_iter}] selecting next candidate (EI)...")
            x_next = self._propose_next()

            # 3) evaluate expensive objective (life-cycle simulation)
            if self.verbose:
                x_str = np.array2string(x_next, precision=self.progress_precision, suppress_small=True)
                print(f"[BO][Iter {global_iter}/{self.max_iter}] evaluating objective at x={x_str} ...")
            eval_t0 = time.perf_counter()
            y_next = float(self.objective_func(x_next))
            eval_elapsed = time.perf_counter() - eval_t0

            # 4) update dataset
            self.X = np.vstack([self.X, x_next.reshape(1, -1)])
            self.y = np.concatenate([self.y, np.array([y_next], dtype=float)])

            # 5) log
            best_idx = int(np.argmin(self.y))
            iter_elapsed = time.perf_counter() - iter_t0
            total_elapsed = time.perf_counter() - t0
            avg_iter = total_elapsed / iter_idx
            eta = avg_iter * (remaining_iter - iter_idx)
            if self.verbose:
                best_x_str = np.array2string(
                    self.X[best_idx], precision=self.progress_precision, suppress_small=True
                )
                print(
                    f"[BO][Iter {global_iter}/{self.max_iter}] "
                    f"y={y_next:.6f} best_y={self.y[best_idx]:.6f} "
                    f"best_x={best_x_str}"
                )
                print(
                    f"[BO][Iter {global_iter}/{self.max_iter}] "
                    f"eval={eval_elapsed:.2f}s iter={iter_elapsed:.2f}s "
                    f"elapsed={total_elapsed:.2f}s eta={eta:.2f}s"
                )
            self._save_history()

        best_idx = int(np.argmin(self.y))
        if self.verbose:
            print(
                f"[BO] finished | best_y={self.y[best_idx]:.6f} "
                f"best_x={np.array2string(self.X[best_idx], precision=self.progress_precision, suppress_small=True)}"
            )
        return BOResult(
            best_x=self.X[best_idx].copy(),
            best_y=float(self.y[best_idx]),
            history=self.history.copy(),
        )
