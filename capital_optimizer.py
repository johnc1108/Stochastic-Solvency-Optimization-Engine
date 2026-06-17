"""
capital_optimizer.py
--------------------
Asset Allocation & Capital Optimization Framework.

Architecture
============
For a given equity weight w ∈ [0, 1], the total asset portfolio is
split at every time step into two buckets:

    Equity bucket   (fraction w)   — grows via GBM exact log-Euler
    Bond bucket     (fraction 1-w) — reinvests continuously at the
                                     stochastic CIR short rate r(t)

The bond bucket at step t+1 is:

    B(t+Δt) = B(t) · exp(r(t) · Δt)          [continuous compounding]

Total assets per path:

    A(t) = w · S(t) + (1-w) · B(t)

Liabilities are discounted by the same CIR paths as in SolvencyEngine
(trapezoidal discount factor, O(Δt²) accuracy).

The optimizer sweeps over all equity weights, records four metrics per
weight, then identifies the Optimal Regulatory Allocation — the highest
equity weight that keeps P[Ruin] below a configurable threshold.

Dependencies
------------
    numpy, matplotlib
    simulation_engine  ← CIRSimulator
    solvency_engine    ← SolvencyEngine (liability discounting only)

Usage
-----
    from simulation_engine import CIRSimulator

    cir = CIRSimulator(kappa=1.5, theta=0.04, sigma=0.08,
                       r0=0.03, T=5.0, steps=1260)
    cir.simulate_paths(num_paths=10_000)

    opt = CapitalOptimizer(
        cir_simulator=cir,
        mu=0.07,
        market_sigma=0.18,
        S0=1_000.0,
        face_value=950.0,
        correlation=-0.25,
        ruin_threshold=0.05,
        seed=42,
    )
    results = opt.evaluate_allocations(weight_steps=11)
    opt.plot()
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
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

TRADING_DAYS_PER_YEAR: int = 252


# ---------------------------------------------------------------------------
# Per-weight result container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AllocationResult:
    """
    Solvency and capital metrics for a single equity allocation weight.

    Attributes
    ----------
    equity_weight : float
        Fraction of the portfolio allocated to equity (0.0 → 1.0).
    bond_weight : float
        Fraction allocated to the CIR bond bucket (= 1 - equity_weight).
    expected_nav : float
        Mean terminal NAV across all Monte Carlo paths.
    nav_volatility : float
        Standard deviation of terminal NAV — measure of outcome dispersion.
    prob_of_ruin : float
        Fraction of paths where terminal NAV < 0.
    expected_shortfall_95 : float
        Mean NAV of the worst 5 % of paths (ES / CVaR).
    var_nav_95 : float
        5th percentile of terminal NAV (lower-tail VaR).
    expected_terminal_assets : float
        Mean terminal asset value.
    expected_terminal_liabilities : float
        Mean terminal liability PV.
    solvency_capital_requirement : float
        Capital buffer needed to bring the 5th-percentile NAV to zero.
        SCR = max(0, −VaR_95).  Positive when VaR is negative.
    """

    equity_weight: float
    bond_weight: float
    expected_nav: float
    nav_volatility: float
    prob_of_ruin: float
    expected_shortfall_95: float
    var_nav_95: float
    expected_terminal_assets: float
    expected_terminal_liabilities: float
    solvency_capital_requirement: float

    def __str__(self) -> str:
        return (
            f"w={self.equity_weight:.0%}  "
            f"E[NAV]={self.expected_nav:>9,.2f}  "
            f"σ(NAV)={self.nav_volatility:>9,.2f}  "
            f"P[Ruin]={self.prob_of_ruin:>6.2%}  "
            f"ES95={self.expected_shortfall_95:>9,.2f}  "
            f"SCR={self.solvency_capital_requirement:>8,.2f}"
        )


# ---------------------------------------------------------------------------
# Optimization sweep result container
# ---------------------------------------------------------------------------
@dataclass
class OptimizationResults:
    """
    Full sweep results across all evaluated equity weights.

    Attributes
    ----------
    results : list[AllocationResult]
        One entry per evaluated weight, ordered by increasing equity_weight.
    optimal : AllocationResult or None
        The AllocationResult corresponding to the regulatory-optimal
        weight (highest w with P[Ruin] ≤ ruin_threshold), or None if
        no weight satisfies the constraint.
    ruin_threshold : float
        The P[Ruin] constraint used to identify the optimal allocation.
    """

    results: list[AllocationResult] = field(default_factory=list)
    optimal: Optional[AllocationResult] = None
    ruin_threshold: float = 0.05

    def summary_table(self) -> str:
        header = (
            f"\n{'═' * 82}\n"
            f"  Capital Optimization Sweep  "
            f"(ruin threshold = {self.ruin_threshold:.1%})\n"
            f"{'═' * 82}\n"
            f"  {'Weight':>6}  {'E[NAV]':>10}  {'σ(NAV)':>10}  "
            f"{'P[Ruin]':>8}  {'ES 95%':>10}  {'SCR':>10}\n"
            f"  {'─'*6}  {'─'*10}  {'─'*10}  {'─'*8}  {'─'*10}  {'─'*10}"
        )
        rows = []
        for r in self.results:
            marker = " ◄ OPTIMAL" if (
                self.optimal is not None
                and abs(r.equity_weight - self.optimal.equity_weight) < 1e-9
            ) else ""
            rows.append(
                f"  {r.equity_weight:>5.0%}  "
                f"{r.expected_nav:>10,.2f}  "
                f"{r.nav_volatility:>10,.2f}  "
                f"{r.prob_of_ruin:>7.2%}  "
                f"{r.expected_shortfall_95:>10,.2f}  "
                f"{r.solvency_capital_requirement:>10,.2f}"
                f"{marker}"
            )
        footer = f"{'═' * 82}"
        return "\n".join([header] + rows + [footer])


# ---------------------------------------------------------------------------
# Capital Optimizer
# ---------------------------------------------------------------------------
class CapitalOptimizer:
    """
    Asset Allocation & Capital Optimization Framework.

    Sweeps equity weights from 0 % to 100 %, evaluates a full stochastic
    balance sheet for each weight using the supplied CIR rate paths, and
    identifies the optimal regulatory allocation subject to a ruin
    probability constraint.

    Parameters
    ----------
    cir_simulator : CIRSimulator
        A fully-run CIRSimulator instance (``simulate_paths()`` already
        called).  Its ``.paths`` and ``.time_grid`` attributes are consumed
        directly — the rate matrix is shared across all weight evaluations
        to ensure like-for-like comparison.
    mu : float
        Annualised GBM drift of the equity portfolio.
    market_sigma : float
        Annualised GBM volatility of the equity portfolio.
    S0 : float
        Initial total asset value at t = 0.
    face_value : float
        Fixed nominal liability obligation due at terminal time T.
    correlation : float, optional
        Instantaneous correlation ρ ∈ (−1, 1) between equity GBM
        Brownian and CIR Brownian.  Default −0.25.
    ruin_threshold : float, optional
        Maximum tolerated Probability of Ruin for the regulatory
        optimal allocation.  Default 0.05 (5 %).
    confidence_level : float, optional
        Confidence level for VaR / ES computation.  Default 0.95.
    seed : int, optional
        Base random seed.  Each weight evaluation uses ``seed + i``
        so results are reproducible but weights are not correlated
        through shared noise.

    Raises
    ------
    ValueError
        If any parameter is outside its valid domain.
    RuntimeError
        If the supplied CIRSimulator has no paths (simulate_paths not
        yet called).

    Examples
    --------
    >>> from simulation_engine import CIRSimulator
    >>> cir = CIRSimulator(kappa=1.5, theta=0.04, sigma=0.08,
    ...                    r0=0.03, T=5.0, steps=1260)
    >>> cir.simulate_paths(num_paths=10_000)
    >>> opt = CapitalOptimizer(cir_simulator=cir, mu=0.07,
    ...                        market_sigma=0.18, S0=1_000.0,
    ...                        face_value=950.0, ruin_threshold=0.05)
    >>> results = opt.evaluate_allocations(weight_steps=11)
    >>> print(results.summary_table())
    >>> opt.plot()
    """

    def __init__(
        self,
        cir_simulator: object,          # CIRSimulator — typed as object to avoid
        mu: float,                       # circular import; duck-typed at runtime
        market_sigma: float,
        S0: float,
        face_value: float,
        correlation: float = -0.25,
        ruin_threshold: float = 0.05,
        confidence_level: float = 0.95,
        seed: Optional[int] = 42,
    ) -> None:
        # ── Validate CIR simulator ──────────────────────────────────────────
        if not hasattr(cir_simulator, "paths") or cir_simulator.paths is None:  # type: ignore[union-attr]
            raise RuntimeError(
                "cir_simulator.paths is None — call simulate_paths() first."
            )

        # ── Validate scalar parameters ──────────────────────────────────────
        errors: list[str] = []
        if market_sigma <= 0:
            errors.append(f"market_sigma must be > 0, got {market_sigma}")
        if S0 <= 0:
            errors.append(f"S0 must be > 0, got {S0}")
        if face_value <= 0:
            errors.append(f"face_value must be > 0, got {face_value}")
        if not -1.0 < correlation < 1.0:
            errors.append(f"correlation must be in (−1, 1), got {correlation}")
        if not 0.0 < ruin_threshold < 1.0:
            errors.append(f"ruin_threshold must be in (0, 1), got {ruin_threshold}")
        if not 0.0 < confidence_level < 1.0:
            errors.append(f"confidence_level must be in (0, 1), got {confidence_level}")
        if errors:
            raise ValueError("CapitalOptimizer errors:\n  " + "\n  ".join(errors))

        # ── Store CIR data ──────────────────────────────────────────────────
        self.rate_matrix: NDArray[np.float64] = np.asarray(
            cir_simulator.paths, dtype=np.float64   # type: ignore[union-attr]
        )
        self.time_grid: NDArray[np.float64] = np.asarray(
            cir_simulator.time_grid, dtype=np.float64  # type: ignore[union-attr]
        )
        self.steps: int     = self.rate_matrix.shape[0] - 1
        self.num_paths: int = self.rate_matrix.shape[1]
        self.T: float       = float(self.time_grid[-1])
        self.dt: float      = float(self.time_grid[1] - self.time_grid[0])

        # ── Store model parameters ──────────────────────────────────────────
        self.mu: float              = float(mu)
        self.market_sigma: float    = float(market_sigma)
        self.S0: float              = float(S0)
        self.face_value: float      = float(face_value)
        self.correlation: float     = float(correlation)
        self.ruin_threshold: float  = float(ruin_threshold)
        self.confidence_level: float = float(confidence_level)
        self.seed: Optional[int]    = seed

        # ── Pre-compute liability paths (shared across all weights) ─────────
        # Doing this once here saves N_weights × steps × num_paths operations
        logger.info(
            "Pre-computing stochastic liability discount factors "
            "(%d paths × %d steps) …",
            self.num_paths, self.steps,
        )
        self.liability_paths: NDArray[np.float64] = self._compute_liability_paths()

        # ── Pre-compute GBM equity paths (shared; re-scaled per weight) ────
        # The equity component S(t) is independent of w; we compute it once
        # and scale by w at evaluation time.
        logger.info("Pre-computing GBM equity paths …")
        self._equity_paths: NDArray[np.float64] = self._simulate_equity_paths(
            rng=np.random.default_rng(self.seed)
        )

        # ── Pre-compute bond bucket accumulation factor paths ───────────────
        # Bond bucket: B(t) = S0 * exp(∫_0^t r(s) ds)  scaled to unit initial
        # We store the accumulation factors so the bond bucket for any weight
        # is simply (1-w) * S0 * bond_factors[t]
        logger.info("Pre-computing CIR bond accumulation factors …")
        self._bond_factors: NDArray[np.float64] = self._compute_bond_factors()

        # Populated by evaluate_allocations()
        self.optimization_results: Optional[OptimizationResults] = None

        logger.info(
            "CapitalOptimizer ready — paths=%d  steps=%d  T=%.1f yr  "
            "μ=%.3f  σ=%.3f  S₀=%.0f  F=%.0f  ρ=%.2f  "
            "ruin_threshold=%.1%%",
            self.num_paths, self.steps, self.T,
            self.mu, self.market_sigma, self.S0, self.face_value,
            self.correlation, self.ruin_threshold * 100,
        )

    # =========================================================================
    # Private helpers
    # =========================================================================

    def _simulate_equity_paths(
        self, rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """
        Simulate normalised equity paths (S₀ = 1) via exact GBM log-Euler.

        Using a unit initial value means the w-scaled equity component is
        simply  w * S0 * equity_paths[t]  — computed in O(1) per weight.

        Cholesky correlation is applied between the GBM Brownian and a
        proxy CIR Brownian (re-drawn; the true CIR increments are not
        exposed by CIRSimulator's public API).

        Returns
        -------
        NDArray[np.float64]
            Shape ``(steps + 1, num_paths)`` with equity_paths[0] ≡ 1.0.
        """
        Z_indep: NDArray[np.float64] = rng.standard_normal(
            (self.steps, self.num_paths)
        )

        if abs(self.correlation) > 1e-9:
            Z_proxy: NDArray[np.float64] = rng.standard_normal(
                (self.steps, self.num_paths)
            )
            rho = self.correlation
            Z_S = rho * Z_proxy + np.sqrt(1.0 - rho ** 2) * Z_indep
        else:
            Z_S = Z_indep

        drift_const: float = (self.mu - 0.5 * self.market_sigma ** 2) * self.dt
        vol_sqrt_dt: float = self.market_sigma * np.sqrt(self.dt)

        log_increments: NDArray[np.float64] = drift_const + vol_sqrt_dt * Z_S
        log_paths = np.empty((self.steps + 1, self.num_paths), dtype=np.float64)
        log_paths[0, :] = 0.0                                    # ln(1) = 0
        log_paths[1:, :] = np.cumsum(log_increments, axis=0)
        return np.exp(log_paths)                                  # normalised to 1 at t=0

    def _compute_bond_factors(self) -> NDArray[np.float64]:
        """
        Compute the CIR bond bucket accumulation factor  exp(∫_0^t r(s) ds).

        Uses the same trapezoidal integration as the liability discounting,
        ensuring internal consistency: the bond earns exactly the rate at
        which the liability is discounted (no arbitrage within the model).

        Returns
        -------
        NDArray[np.float64]
            Shape ``(steps + 1, num_paths)`` with bond_factors[0] ≡ 1.0.
        """
        # Trapezoidal cumulative integral ∫_0^t r(s) ds
        mid_rates: NDArray[np.float64] = (
            0.5 * (self.rate_matrix[:-1, :] + self.rate_matrix[1:, :])
        )
        cum_integral = np.empty((self.steps + 1, self.num_paths), dtype=np.float64)
        cum_integral[0, :] = 0.0
        cum_integral[1:, :] = np.cumsum(mid_rates * self.dt, axis=0)
        return np.exp(cum_integral)                               # factor ≥ 1 always

    def _compute_liability_paths(self) -> NDArray[np.float64]:
        """
        Compute PV of the fixed liability along every CIR path.

        Identical algorithm to ``SolvencyEngine._compute_liability_paths``.
        Pre-computed once and reused across all weight evaluations.

        Returns
        -------
        NDArray[np.float64]
            Shape ``(steps + 1, num_paths)``.
        """
        mid_rates: NDArray[np.float64] = (
            0.5 * (self.rate_matrix[:-1, :] + self.rate_matrix[1:, :])
        )
        cum_integral = np.zeros((self.steps + 1, self.num_paths), dtype=np.float64)
        cum_integral[1:, :] = np.cumsum(mid_rates * self.dt, axis=0)

        total_integral: NDArray[np.float64] = cum_integral[-1, :]
        remaining_integral: NDArray[np.float64] = (
            total_integral[np.newaxis, :] - cum_integral
        )
        return self.face_value * np.exp(-remaining_integral)

    def _build_asset_paths(self, equity_weight: float) -> NDArray[np.float64]:
        """
        Construct total asset paths for a given equity weight.

        A(t, i) = w · S₀ · equity_paths[t, i]
                + (1−w) · S₀ · bond_factors[t, i]

        Both components have been pre-normalised to 1 at t = 0, so the
        total initial asset value is always exactly S₀ regardless of w.

        Parameters
        ----------
        equity_weight : float
            Fraction of assets in equity bucket [0, 1].

        Returns
        -------
        NDArray[np.float64]
            Shape ``(steps + 1, num_paths)``.
        """
        w  = equity_weight
        bw = 1.0 - w
        return self.S0 * (
            w  * self._equity_paths
            + bw * self._bond_factors
        )

    def _evaluate_single_weight(
        self, equity_weight: float
    ) -> AllocationResult:
        """
        Evaluate all solvency metrics for one equity allocation weight.

        Parameters
        ----------
        equity_weight : float
            Fraction of assets in equity [0, 1].

        Returns
        -------
        AllocationResult
        """
        asset_paths: NDArray[np.float64] = self._build_asset_paths(equity_weight)

        # NAV at every time step: shape (steps+1, num_paths)
        nav_paths: NDArray[np.float64] = asset_paths - self.liability_paths

        terminal_nav:   NDArray[np.float64] = nav_paths[-1]
        terminal_assets: NDArray[np.float64] = asset_paths[-1]
        terminal_liabs:  NDArray[np.float64] = self.liability_paths[-1]

        expected_nav    = float(terminal_nav.mean())
        nav_volatility  = float(terminal_nav.std(ddof=1))
        prob_ruin       = float(np.mean(terminal_nav < 0.0))

        # Lower-tail VaR and ES
        var_level = 1.0 - self.confidence_level           # e.g. 0.05
        var_nav   = float(np.quantile(terminal_nav, var_level))
        es_mask   = terminal_nav <= var_nav
        es_nav    = float(terminal_nav[es_mask].mean()) if es_mask.any() else var_nav

        # SCR: capital buffer to plug the shortfall at confidence level
        scr = float(max(0.0, -var_nav))

        exp_assets = float(terminal_assets.mean())
        exp_liabs  = float(terminal_liabs.mean())

        return AllocationResult(
            equity_weight=equity_weight,
            bond_weight=1.0 - equity_weight,
            expected_nav=expected_nav,
            nav_volatility=nav_volatility,
            prob_of_ruin=prob_ruin,
            expected_shortfall_95=es_nav,
            var_nav_95=var_nav,
            expected_terminal_assets=exp_assets,
            expected_terminal_liabilities=exp_liabs,
            solvency_capital_requirement=scr,
        )

    # =========================================================================
    # Public API
    # =========================================================================

    def evaluate_allocations(
        self, weight_steps: int = 11
    ) -> OptimizationResults:
        """
        Sweep equity weights from 0 % to 100 % and evaluate solvency metrics.

        Parameters
        ----------
        weight_steps : int, optional
            Number of weight grid points including 0 % and 100 %.
            Default 11 → [0 %, 10 %, 20 %, …, 100 %].

        Returns
        -------
        OptimizationResults
            Dataclass holding all per-weight results and the identified
            optimal allocation.

        Notes
        -----
        All weight evaluations share the **same** pre-computed equity paths,
        bond factor paths, and liability paths — ensuring that differences
        in metrics across weights are attributable solely to the allocation,
        not to Monte Carlo noise differences between runs.
        """
        if weight_steps < 2:
            raise ValueError(f"weight_steps must be ≥ 2, got {weight_steps}")

        weights: NDArray[np.float64] = np.linspace(0.0, 1.0, weight_steps)
        all_results: list[AllocationResult] = []

        logger.info(
            "Starting allocation sweep — %d weights × %d paths …",
            weight_steps, self.num_paths,
        )

        for idx, w in enumerate(weights):
            result = self._evaluate_single_weight(float(w))
            all_results.append(result)
            logger.info(
                "  [%2d/%d]  %s",
                idx + 1, weight_steps, result,
            )

        # ── Identify optimal regulatory allocation ──────────────────────────
        # Highest equity weight with P[Ruin] ≤ ruin_threshold
        feasible = [r for r in all_results if r.prob_of_ruin <= self.ruin_threshold]
        optimal: Optional[AllocationResult] = (
            max(feasible, key=lambda r: r.equity_weight) if feasible else None
        )

        if optimal is not None:
            logger.info(
                "Optimal regulatory allocation: w=%.0f%%  "
                "P[Ruin]=%.2f%%  E[NAV]=%.2f  SCR=%.2f",
                optimal.equity_weight * 100,
                optimal.prob_of_ruin * 100,
                optimal.expected_nav,
                optimal.solvency_capital_requirement,
            )
        else:
            logger.warning(
                "No feasible allocation found with P[Ruin] ≤ %.1f %%. "
                "Consider increasing S₀ or reducing face_value.",
                self.ruin_threshold * 100,
            )

        self.optimization_results = OptimizationResults(
            results=all_results,
            optimal=optimal,
            ruin_threshold=self.ruin_threshold,
        )
        return self.optimization_results

    def plot(
        self,
        figsize: tuple[int, int] = (15, 11),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Render a two-panel capital optimization diagnostic chart.

        **Panel 1 — Risk-Reward Frontier**
            Scatter plot of Expected Terminal NAV (Y-axis) vs Probability
            of Ruin (X-axis), coloured by equity weight.  A vertical
            dashed line marks the ruin threshold.  The optimal allocation
            is starred and annotated.

        **Panel 2 — Solvency Capital Requirement (SCR) Decomposition**
            Stacked bar chart showing for each weight:
            * Required SCR buffer (red — the capital gap)
            * Expected NAV surplus above zero (green — the capital cushion)
            The two bars together visualise the total capital position.

        Parameters
        ----------
        figsize : tuple[int, int], optional
            Figure size in inches. Default (15, 11).
        save_path : str, optional
            If provided, saves the figure to this path.

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        RuntimeError
            If ``evaluate_allocations()`` has not been called yet.
        """
        if self.optimization_results is None:
            raise RuntimeError(
                "No results to plot. Call `evaluate_allocations()` first."
            )

        res  = self.optimization_results.results
        opt  = self.optimization_results.optimal

        # ── Extract series ──────────────────────────────────────────────────
        weights      = np.array([r.equity_weight    for r in res])
        exp_navs     = np.array([r.expected_nav     for r in res])
        prob_ruins   = np.array([r.prob_of_ruin     for r in res])
        nav_vols     = np.array([r.nav_volatility   for r in res])
        scrs         = np.array([r.solvency_capital_requirement for r in res])
        var_navs     = np.array([r.var_nav_95       for r in res])

        # Surplus bar: E[NAV] clipped at zero (positive territory only)
        surplus      = np.maximum(exp_navs, 0.0)

        # ── Palette ─────────────────────────────────────────────────────────
        CMAP          = plt.cm.RdYlGn_r                  # red (high ruin) → green
        BG            = "#F7F9FC"
        GRID_C        = "#DDE3EA"
        THRESHOLD_C   = "#C0392B"
        OPTIMAL_C     = "#1565C0"
        SCR_C         = "#C62828"
        SURPLUS_C     = "#2E7D32"
        NEUTRAL_C     = "#78909C"

        norm = plt.Normalize(vmin=0.0, vmax=weights.max())
        colors_scatter = [CMAP(norm(w)) for w in weights]

        fig = plt.figure(figsize=figsize, facecolor=BG)
        fig.suptitle(
            f"Asset Allocation & Capital Optimization Frontier\n"
            f"μ={self.mu:.1%}  σ_mkt={self.market_sigma:.1%}  "
            f"S₀={self.S0:,.0f}  F={self.face_value:,.0f}  "
            f"T={self.T:.0f} yr  Paths={self.num_paths:,}  "
            f"Ruin threshold={self.ruin_threshold:.1%}",
            fontsize=13, fontweight="bold", y=0.99,
        )

        gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.42, top=0.92, bottom=0.07)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])

        for ax in (ax1, ax2):
            ax.set_facecolor(BG)
            ax.grid(True, color=GRID_C, linewidth=0.7, linestyle="--", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)

        # ══════════════════════════════════════════════════════════════════════
        # Panel 1 — Risk-Reward Frontier
        # ══════════════════════════════════════════════════════════════════════
        # Scatter: each point is one equity weight
        sc = ax1.scatter(
            prob_ruins, exp_navs,
            c=weights, cmap=CMAP, norm=norm,
            s=110, zorder=4, edgecolors="white", linewidths=0.8,
        )

        # Connect points with a thin line to show the frontier curve
        sorted_idx = np.argsort(prob_ruins)
        ax1.plot(
            prob_ruins[sorted_idx], exp_navs[sorted_idx],
            color=NEUTRAL_C, lw=1.2, alpha=0.55, zorder=3, ls="--",
        )

        # Annotate each point with its weight label
        for r in res:
            ax1.annotate(
                f"{r.equity_weight:.0%}",
                xy=(r.prob_of_ruin, r.expected_nav),
                xytext=(4, 5), textcoords="offset points",
                fontsize=7.5, color="#333333",
            )

        # Ruin threshold vertical line
        ax1.axvline(
            self.ruin_threshold,
            color=THRESHOLD_C, lw=2.0, ls="--", zorder=5,
            label=f"Ruin threshold = {self.ruin_threshold:.1%}",
        )

        # Shade the infeasible region (right of threshold)
        ax1.axvspan(
            self.ruin_threshold, prob_ruins.max() * 1.1,
            color=THRESHOLD_C, alpha=0.06, zorder=1,
            label="Infeasible zone",
        )

        # Optimal allocation star
        if opt is not None:
            ax1.scatter(
                opt.prob_of_ruin, opt.expected_nav,
                marker="*", s=420, color=OPTIMAL_C,
                zorder=6, edgecolors="white", linewidths=0.8,
                label=(
                    f"Optimal: w={opt.equity_weight:.0%}  "
                    f"E[NAV]={opt.expected_nav:,.1f}  "
                    f"P[Ruin]={opt.prob_of_ruin:.2%}"
                ),
            )

        # Colourbar
        cbar = fig.colorbar(sc, ax=ax1, pad=0.01, fraction=0.025)
        cbar.set_label("Equity Weight w", fontsize=9)
        cbar.ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:.0%}")
        )

        ax1.set_xlabel("Probability of Ruin  P[NAV(T) < 0]", fontsize=11)
        ax1.set_ylabel("Expected Terminal NAV  E[NAV(T)]", fontsize=11)
        ax1.set_title(
            "Risk-Reward Frontier  —  Expected NAV vs Probability of Ruin",
            fontsize=11, fontweight="bold",
        )
        ax1.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
        ax1.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
        )
        ax1.legend(fontsize=8.5, framealpha=0.90, loc="upper left")

        # ══════════════════════════════════════════════════════════════════════
        # Panel 2 — SCR Decomposition (stacked bar chart)
        # ══════════════════════════════════════════════════════════════════════
        weight_labels = [f"{w:.0%}" for w in weights]
        x_pos = np.arange(len(weights))
        bar_width = 0.62

        # Bottom layer: surplus NAV (green)
        bars_surplus = ax2.bar(
            x_pos, surplus,
            width=bar_width,
            color=SURPLUS_C, alpha=0.82,
            label="Expected NAV surplus (E[NAV] > 0)",
            zorder=3,
        )

        # Top layer: SCR required (red) — stacked on top of surplus
        # SCR is > 0 only when VaR_95 < 0 → the bar represents the capital
        # that must be injected to bring the 5th-percentile outcome to zero
        bars_scr = ax2.bar(
            x_pos, scrs,
            width=bar_width,
            bottom=surplus,
            color=SCR_C, alpha=0.82,
            label="Solvency Capital Requirement (SCR = max(0, −VaR₅%))",
            zorder=3,
        )

        # NAV volatility overlay (secondary axis)
        ax2b = ax2.twinx()
        ax2b.plot(
            x_pos, nav_vols,
            color="#E65100", lw=2.0, ls="-.", marker="o",
            markersize=5, zorder=5,
            label="σ(NAV) — outcome volatility",
        )
        ax2b.set_ylabel("NAV Volatility  σ(NAV(T))", fontsize=10, color="#E65100")
        ax2b.tick_params(axis="y", labelcolor="#E65100")
        ax2b.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
        )
        ax2b.spines[["top"]].set_visible(False)

        # Mark optimal allocation
        if opt is not None:
            opt_idx = next(
                i for i, r in enumerate(res)
                if abs(r.equity_weight - opt.equity_weight) < 1e-9
            )
            ax2.axvline(
                opt_idx, color=OPTIMAL_C, lw=2.2, ls="--", zorder=6,
                label=f"Optimal w = {opt.equity_weight:.0%}",
            )

        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(weight_labels, fontsize=9)
        ax2.set_xlabel("Equity Allocation Weight  w", fontsize=11)
        ax2.set_ylabel("Capital  (monetary units)", fontsize=11)
        ax2.set_title(
            "Solvency Capital Decomposition  —  "
            "Required SCR  +  Expected NAV Surplus  +  NAV Volatility",
            fontsize=11, fontweight="bold",
        )
        ax2.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:,.0f}")
        )

        # Combined legend (primary + secondary axes)
        handles1, labels1 = ax2.get_legend_handles_labels()
        handles2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(
            handles1 + handles2, labels1 + labels2,
            fontsize=8.5, framealpha=0.90, loc="upper left",
        )

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Figure saved → %s", save_path)

        plt.show()
        return fig


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from simulation_engine import CIRSimulator
    except ImportError as exc:
        raise SystemExit(
            "Could not import CIRSimulator from simulation_engine.py. "
            "Ensure simulation_engine.py is in the same directory or on PYTHONPATH."
        ) from exc

    # ── Institutional parameters ─────────────────────────────────────────
    #
    #   Same base scenario as solvency_engine.py so results are comparable:
    #
    #   CIR:  κ=1.5  θ=4%  σ=8%  r₀=3%   (rising rate environment)
    #   GBM:  μ=7%   σ=18%                 (diversified equity market)
    #   S₀=1000   F=950  (5.3% initial surplus buffer)
    #   ρ=−0.25          (flight-to-quality correlation)
    #   Horizon: 5 years / 1260 daily steps
    #
    #   Two thresholds tested:
    #     • 5% ruin threshold  — standard institutional tolerance
    #     • 1% ruin threshold  — Solvency II / Basel III stress threshold
    # ─────────────────────────────────────────────────────────────────────

    NUM_PATHS    = 10_000
    STEPS        = 1_260
    T_HORIZON    = 5.0
    RUIN_THRESH  = 0.05      # change to 0.01 for Solvency II style

    print("\n[1/3] Simulating CIR interest rate environment …")
    cir = CIRSimulator(
        kappa=1.5,
        theta=0.04,
        sigma=0.08,
        r0=0.03,
        T=T_HORIZON,
        steps=STEPS,
    )
    cir.simulate_paths(num_paths=NUM_PATHS)

    print("[2/3] Initialising Capital Optimizer …")
    optimizer = CapitalOptimizer(
        cir_simulator=cir,
        mu=0.07,
        market_sigma=0.18,
        S0=1_000.0,
        face_value=950.0,
        correlation=-0.25,
        ruin_threshold=RUIN_THRESH,
        confidence_level=0.95,
        seed=42,
    )

    print("[3/3] Running allocation sweep (0 % → 100 %, 10 % steps) …\n")
    results = optimizer.evaluate_allocations(weight_steps=11)

    print(results.summary_table())

    if results.optimal is not None:
        print(
            f"\n  Regulatory optimal allocation : "
            f"w = {results.optimal.equity_weight:.0%}\n"
            f"  Expected terminal NAV        : "
            f"{results.optimal.expected_nav:,.2f}\n"
            f"  Probability of Ruin          : "
            f"{results.optimal.prob_of_ruin:.2%}\n"
            f"  Solvency Capital Requirement : "
            f"{results.optimal.solvency_capital_requirement:,.2f}\n"
        )
    else:
        print(
            f"\n  ⚠  No allocation satisfies the "
            f"{RUIN_THRESH:.0%} ruin threshold. "
            "Increase S₀ or reduce face_value.\n"
        )

    optimizer.plot()