"""
simulation_engine.py
--------------------
Cox-Ingersoll-Ross (CIR) Stochastic Simulation Engine.

The CIR model describes the evolution of a short rate r(t) via the SDE:

    dr(t) = κ(θ − r(t)) dt + σ √r(t) dW(t)

where:
    κ  — mean reversion speed  (kappa)
    θ  — long-term mean        (theta)
    σ  — volatility            (sigma)
    W  — standard Brownian motion

The Feller condition  2κθ ≥ σ²  guarantees strict positivity of r(t)
analytically, but under Euler-Maruyama discretisation small negative values
can still appear.  This engine enforces non-negativity via full truncation
(the safest and most common industry approach) before the square-root step.

Dependencies
------------
    Python ≥ 3.10  (walrus operator, match, PEP 604 unions)
    numpy, pandas, matplotlib  (all standard in any quant environment)

Usage
-----
    sim = CIRSimulator(kappa=2.0, theta=0.05, sigma=0.1, r0=0.03, T=1.0, steps=252)
    sim.simulate_paths(num_paths=10_000)
    sim.plot_simulation()
    metrics = sim.calculate_risk_metrics()
    print(metrics)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Optional

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Risk metric container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskMetrics:
    """Terminal-distribution risk statistics for a CIR simulation."""

    num_paths: int
    expected_terminal_rate: float
    var_95: float
    expected_shortfall_95: float
    feller_satisfied: bool

    # Analytical CIR terminal mean for validation
    analytical_mean: float

    def __str__(self) -> str:
        feller_flag = "✓ satisfied" if self.feller_satisfied else "✗ violated (negative paths possible)"
        return (
            f"\n{'─' * 52}\n"
            f"  CIR Terminal Risk Metrics  ({self.num_paths:,} paths)\n"
            f"{'─' * 52}\n"
            f"  Expected terminal rate  : {self.expected_terminal_rate:.6f}  "
            f"({self.expected_terminal_rate * 100:.4f} %)\n"
            f"  Analytical E[r(T)]      : {self.analytical_mean:.6f}  "
            f"({self.analytical_mean * 100:.4f} %)\n"
            f"  95 % VaR  (upper tail)  : {self.var_95:.6f}  "
            f"({self.var_95 * 100:.4f} %)\n"
            f"  Expected Shortfall 95 % : {self.expected_shortfall_95:.6f}  "
            f"({self.expected_shortfall_95 * 100:.4f} %)\n"
            f"  Feller condition 2κθ≥σ²: {feller_flag}\n"
            f"{'─' * 52}"
        )


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
class CIRSimulator:
    """
    Vectorised Euler-Maruyama simulation engine for the CIR interest-rate model.

    Parameters
    ----------
    kappa : float
        Mean reversion speed κ > 0.
    theta : float
        Long-term mean rate θ > 0.
    sigma : float
        Instantaneous volatility σ > 0.
    r0 : float
        Initial short rate r(0) > 0.
    T : float
        Time horizon in years (T > 0).
    steps : int
        Number of discrete time steps (e.g. 252 for daily over 1 year).

    Raises
    ------
    ValueError
        If any parameter is outside its valid domain.

    Notes
    -----
    Feller condition: if  2κθ ≥ σ²  the process never reaches zero
    analytically.  The engine logs a warning when the condition is violated
    and applies full truncation  max(r, 0)  before the diffusion term so
    the simulated paths remain non-negative regardless.

    Examples
    --------
    >>> sim = CIRSimulator(kappa=2.0, theta=0.05, sigma=0.1,
    ...                    r0=0.03, T=1.0, steps=252)
    >>> sim.simulate_paths(num_paths=10_000)
    >>> metrics = sim.calculate_risk_metrics()
    >>> print(metrics)
    >>> sim.plot_simulation()
    """

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        r0: float,
        T: float,
        steps: int,
    ) -> None:
        self._validate_params(kappa, theta, sigma, r0, T, steps)

        self.kappa: float = float(kappa)
        self.theta: float = float(theta)
        self.sigma: float = float(sigma)
        self.r0: float = float(r0)
        self.T: float = float(T)
        self.steps: int = int(steps)

        self.dt: float = self.T / self.steps
        self.time_grid: NDArray[np.float64] = np.linspace(0.0, self.T, self.steps + 1)

        # Populated by simulate_paths()
        self.paths: Optional[NDArray[np.float64]] = None
        self.num_paths: int = 0

        # Feller condition check
        feller_lhs = 2.0 * self.kappa * self.theta
        feller_rhs = self.sigma ** 2
        self.feller_satisfied: bool = feller_lhs >= feller_rhs

        if not self.feller_satisfied:
            warnings.warn(
                f"Feller condition violated: 2κθ = {feller_lhs:.4f} < σ² = {feller_rhs:.4f}. "
                "Zero is reachable analytically; full truncation enforced in discretisation.",
                UserWarning,
                stacklevel=2,
            )
        else:
            logger.info(
                "Feller condition satisfied: 2κθ = %.4f ≥ σ² = %.4f",
                feller_lhs,
                feller_rhs,
            )

        logger.info(
            "CIRSimulator initialised — κ=%.3f  θ=%.4f  σ=%.4f  "
            "r₀=%.4f  T=%.2f yr  steps=%d  dt=%.6f",
            self.kappa, self.theta, self.sigma,
            self.r0, self.T, self.steps, self.dt,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_params(
        kappa: float,
        theta: float,
        sigma: float,
        r0: float,
        T: float,
        steps: int,
    ) -> None:
        """Validate all constructor parameters."""
        errors: list[str] = []
        if kappa <= 0:
            errors.append(f"kappa must be > 0, got {kappa}")
        if theta <= 0:
            errors.append(f"theta must be > 0, got {theta}")
        if sigma <= 0:
            errors.append(f"sigma must be > 0, got {sigma}")
        if r0 <= 0:
            errors.append(f"r0 must be > 0, got {r0}")
        if T <= 0:
            errors.append(f"T must be > 0, got {T}")
        if not isinstance(steps, int) or steps < 1:
            errors.append(f"steps must be a positive integer, got {steps}")
        if errors:
            raise ValueError("CIRSimulator parameter errors:\n  " + "\n  ".join(errors))

    def _require_paths(self) -> None:
        """Raise RuntimeError if simulate_paths() has not been called."""
        if self.paths is None:
            raise RuntimeError(
                "No paths available. Call `simulate_paths()` first."
            )

    # ------------------------------------------------------------------
    # Step 1 — Simulation
    # ------------------------------------------------------------------
    def simulate_paths(self, num_paths: int = 10_000) -> NDArray[np.float64]:
        """
        Generate Monte Carlo paths via vectorised Euler-Maruyama discretisation.

        Discretisation scheme (full truncation):

            r̃(t+Δt) = r(t) + κ(θ − r(t))Δt + σ√max(r(t), 0) · ε√Δt
            r(t+Δt)  = max(r̃(t+Δt), 0)          ← reflect at zero

        The double non-negativity guard (truncation inside the diffusion
        *and* reflection on the updated value) ensures that no negative
        rates survive into subsequent steps regardless of how large the
        Brownian increment is.

        Parameters
        ----------
        num_paths : int, optional
            Number of Monte Carlo paths. Default 10 000.

        Returns
        -------
        NDArray[np.float64]
            Shape ``(steps + 1, num_paths)`` array of simulated rates.
            Row 0 is the initial value ``r0`` broadcast across all paths.

        Notes
        -----
        Memory footprint ≈  ``(steps + 1) × num_paths × 8``  bytes.
        For 252 steps × 100 000 paths this is ≈ 202 MB — be mindful
        when scaling up.
        """
        if num_paths < 1:
            raise ValueError(f"num_paths must be ≥ 1, got {num_paths}")

        logger.info("Simulating %d paths × %d steps …", num_paths, self.steps)

        # Pre-allocate full path matrix for memory locality
        paths: NDArray[np.float64] = np.empty(
            (self.steps + 1, num_paths), dtype=np.float64
        )
        paths[0, :] = self.r0

        # Pre-sample all Brownian increments at once (vectorised, cache-friendly)
        # Shape: (steps, num_paths)
        rng = np.random.default_rng()   # PCG64 — faster and higher quality than legacy MT
        Z: NDArray[np.float64] = rng.standard_normal((self.steps, num_paths))

        sqrt_dt: float = np.sqrt(self.dt)

        for t in range(self.steps):
            r_t = paths[t]                          # view, no copy

            # Drift:  κ(θ − r) Δt
            drift: NDArray[np.float64] = self.kappa * (self.theta - r_t) * self.dt

            # Diffusion:  σ √max(r,0) ε √Δt   — inner truncation prevents
            #             imaginary sqrt under Feller-violated regimes
            diffusion: NDArray[np.float64] = (
                self.sigma * np.sqrt(np.maximum(r_t, 0.0)) * Z[t] * sqrt_dt
            )

            # Outer reflection: clamp final value ≥ 0
            paths[t + 1] = np.maximum(r_t + drift + diffusion, 0.0)

        # Diagnostics
        terminal = paths[-1]
        neg_count = int(np.sum(terminal < 0))
        logger.info(
            "Simulation complete — terminal stats: "
            "mean=%.6f  std=%.6f  min=%.6f  max=%.6f  neg_count=%d",
            terminal.mean(), terminal.std(),
            terminal.min(), terminal.max(), neg_count,
        )

        self.paths = paths
        self.num_paths = num_paths
        return paths

    # ------------------------------------------------------------------
    # Step 2 — Visualisation
    # ------------------------------------------------------------------
    def plot_simulation(
        self,
        num_display_paths: int = 50,
        figsize: tuple[int, int] = (14, 10),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Render a two-panel diagnostic chart.

        **Top panel** — Spaghetti plot of the first ``num_display_paths``
        simulated paths with the long-term mean θ highlighted.

        **Bottom panel** — Histogram of terminal rate values with 95th
        percentile VaR and Expected Shortfall annotations.

        Parameters
        ----------
        num_display_paths : int, optional
            Number of paths drawn in the top panel. Default 50.
        figsize : tuple[int, int], optional
            Figure dimensions in inches (width, height). Default (14, 10).
        save_path : str, optional
            If provided, saves the figure to this path (e.g. ``"cir.png"``).

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        RuntimeError
            If ``simulate_paths()`` has not been called yet.
        """
        self._require_paths()

        metrics = self.calculate_risk_metrics()

        # ── Colour palette ─────────────────────────────────────────────────
        PATH_COLOR   = "#4C72B0"
        MEAN_COLOR   = "#DD3497"
        VAR_COLOR    = "#E84545"
        ES_COLOR     = "#FF8C00"
        HIST_COLOR   = "#4C72B0"
        BG_COLOR     = "#F8F9FA"
        GRID_COLOR   = "#DEE2E6"

        fig = plt.figure(figsize=figsize, facecolor=BG_COLOR)
        gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.38)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])

        for ax in (ax1, ax2):
            ax.set_facecolor(BG_COLOR)
            ax.grid(True, color=GRID_COLOR, linewidth=0.7, linestyle="--", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)

        n_display = min(num_display_paths, self.num_paths)
        alpha_path = max(0.07, min(0.35, 15.0 / n_display))

        # ── Panel 1: Simulated paths ────────────────────────────────────────
        for i in range(n_display):
            ax1.plot(
                self.time_grid,
                self.paths[:, i],
                color=PATH_COLOR,
                linewidth=0.55,
                alpha=alpha_path,
                zorder=1,
            )

        # Mean path across all simulations
        mean_path: NDArray[np.float64] = self.paths.mean(axis=1)
        ax1.plot(
            self.time_grid, mean_path,
            color=MEAN_COLOR,
            linewidth=1.8,
            linestyle="--",
            label=f"Simulated mean path",
            zorder=3,
        )

        # Long-term mean θ
        ax1.axhline(
            self.theta,
            color=MEAN_COLOR,
            linewidth=2.5,
            linestyle="-",
            label=f"Long-term mean θ = {self.theta:.4f}",
            zorder=4,
        )

        # Analytical mean: E[r(T)] = r0·e^{-κT} + θ(1 − e^{-κT})
        ax1.axhline(
            metrics.analytical_mean,
            color="#2CA02C",
            linewidth=1.5,
            linestyle=":",
            label=f"Analytical E[r(T)] = {metrics.analytical_mean:.4f}",
            zorder=4,
        )

        ax1.set_xlabel("Time (years)", fontsize=11)
        ax1.set_ylabel("Short Rate r(t)", fontsize=11)
        ax1.set_title(
            f"CIR Simulation — {n_display} of {self.num_paths:,} paths  "
            f"(κ={self.kappa}, θ={self.theta}, σ={self.sigma}, r₀={self.r0})",
            fontsize=12, fontweight="bold",
        )
        ax1.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=2))
        ax1.legend(fontsize=9, framealpha=0.85, loc="upper right")

        # ── Panel 2: Terminal distribution ─────────────────────────────────
        terminal: NDArray[np.float64] = self.paths[-1]

        ax2.hist(
            terminal,
            bins=80,
            density=True,
            color=HIST_COLOR,
            alpha=0.70,
            edgecolor="white",
            linewidth=0.3,
            label="Terminal distribution",
            zorder=2,
        )

        # VaR line (95th percentile — upper tail, rate spike risk)
        ax2.axvline(
            metrics.var_95,
            color=VAR_COLOR,
            linewidth=2.2,
            linestyle="--",
            label=f"95 % VaR = {metrics.var_95:.4f}  ({metrics.var_95 * 100:.2f} %)",
            zorder=4,
        )

        # Expected shortfall
        ax2.axvline(
            metrics.expected_shortfall_95,
            color=ES_COLOR,
            linewidth=2.2,
            linestyle="-.",
            label=f"ES (CVaR 95 %) = {metrics.expected_shortfall_95:.4f}  "
                  f"({metrics.expected_shortfall_95 * 100:.2f} %)",
            zorder=4,
        )

        # θ reference
        ax2.axvline(
            self.theta,
            color=MEAN_COLOR,
            linewidth=2.0,
            linestyle="-",
            label=f"θ = {self.theta:.4f}",
            zorder=4,
        )

        # Shade the tail beyond VaR
        x_tail = terminal[terminal >= metrics.var_95]
        if len(x_tail):
            ax2.hist(
                x_tail,
                bins=30,
                density=True,
                color=VAR_COLOR,
                alpha=0.30,
                edgecolor="none",
                zorder=3,
                label="_nolegend_",
            )

        ax2.set_xlabel("Terminal Short Rate r(T)", fontsize=11)
        ax2.set_ylabel("Density", fontsize=11)
        ax2.set_title(
            f"Terminal Rate Distribution  (T = {self.T} yr,  "
            f"{self.num_paths:,} paths)",
            fontsize=12, fontweight="bold",
        )
        ax2.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=2))
        ax2.legend(fontsize=9, framealpha=0.85, loc="upper right")

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Figure saved → %s", save_path)

        plt.show()
        return fig

    # ------------------------------------------------------------------
    # Step 3 — Risk metrics
    # ------------------------------------------------------------------
    def calculate_risk_metrics(self, confidence_level: float = 0.95) -> RiskMetrics:
        """
        Compute risk statistics on the terminal rate distribution r(T).

        Metrics
        -------
        Expected terminal rate
            Empirical mean of r(T) across all paths.
        Value at Risk (VaR)
            The ``confidence_level`` upper quantile of r(T).  In an
            interest-rate context, the *upper* tail represents adverse
            rate spikes — the convention here matches fixed-income risk
            desks that monitor unexpected rate rises.
        Expected Shortfall (ES / CVaR)
            Mean of all r(T) values that exceed the VaR threshold —
            the average severity of the worst ``1 − confidence_level``
            fraction of outcomes.
        Analytical mean
            Closed-form CIR expected value:
            E[r(T)] = r₀ e^{−κT} + θ(1 − e^{−κT})

        Parameters
        ----------
        confidence_level : float, optional
            Quantile for VaR / ES computation. Default 0.95.

        Returns
        -------
        RiskMetrics
            Frozen dataclass with all computed statistics.

        Raises
        ------
        RuntimeError
            If ``simulate_paths()`` has not been called yet.
        ValueError
            If ``confidence_level`` is outside (0, 1).
        """
        if not 0.0 < confidence_level < 1.0:
            raise ValueError(
                f"confidence_level must be in (0, 1), got {confidence_level}"
            )

        self._require_paths()

        terminal: NDArray[np.float64] = self.paths[-1]

        expected_terminal = float(terminal.mean())

        # Upper-tail VaR: rate above which only (1-cl) % of paths end
        var_threshold = float(np.quantile(terminal, confidence_level))

        # ES: conditional mean of paths breaching VaR
        tail_mask: NDArray[np.bool_] = terminal >= var_threshold
        es = float(terminal[tail_mask].mean()) if tail_mask.any() else var_threshold

        # Analytical CIR mean: E[r(T)] = r0·exp(−κT) + θ·(1−exp(−κT))
        exp_kT = np.exp(-self.kappa * self.T)
        analytical_mean = float(self.r0 * exp_kT + self.theta * (1.0 - exp_kT))

        metrics = RiskMetrics(
            num_paths=self.num_paths,
            expected_terminal_rate=expected_terminal,
            var_95=var_threshold,
            expected_shortfall_95=es,
            feller_satisfied=self.feller_satisfied,
            analytical_mean=analytical_mean,
        )

        logger.info("Risk metrics computed: %s", metrics)
        return metrics


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ── Realistic test scenario ─────────────────────────────────────────────
    #   κ = 2.0   — moderate mean reversion (≈ 6-month half-life)
    #   θ = 0.05  — 5 % long-run rate (plausible developed-market neutral rate)
    #   σ = 0.10  — moderate volatility
    #   r₀= 0.03  — current rate 3 % (below equilibrium → expect upward drift)
    #   T = 1.0   — one-year horizon
    #   steps = 252 — daily steps
    # ────────────────────────────────────────────────────────────────────────

    sim = CIRSimulator(
        kappa=2.0,
        theta=0.05,
        sigma=0.10,
        r0=0.03,
        T=1.0,
        steps=252,
    )

    sim.simulate_paths(num_paths=10_000)

    metrics: RiskMetrics = sim.calculate_risk_metrics(confidence_level=0.95)
    print(metrics)

    sim.plot_simulation(num_display_paths=50)