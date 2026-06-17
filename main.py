"""
main.py
-------
Master Orchestration Script — End-to-End Stochastic Solvency Pipeline.

Pipeline stages
===============
  Stage 1 ── FinancialDataPipeline
             Download historical equity prices, compute log returns,
             extract annualised market metrics (μ, σ, skewness, kurtosis).
             The realised μ and σ feed directly into the forward simulation
             as calibrated GBM parameters.

  Stage 2 ── CIRSimulator
             Simulate 10,000 stochastic short-rate paths via Euler-Maruyama
             discretisation over a 5-year horizon (1,260 daily steps).

  Stage 3 ── SolvencyEngine
             Build the full stochastic balance sheet at the base-case
             allocation (60 % equity / 40 % bond) to establish the
             pre-optimisation probability of ruin and capital position.

  Stage 4 ── CapitalOptimizer
             Sweep equity weights 0 % → 100 % in 10 % increments.
             Identify the regulatory-optimal allocation subject to the
             P[Ruin] ≤ 5 % constraint.
             Save the optimisation dashboard to disk as a PNG — no
             interactive plt.show() call is made.

Outputs
=======
  • final_solvency_frontier.png  ← high-resolution optimisation dashboard
  • Terminal ASCII summary report

Usage
=====
    python main.py

All four module files must reside in the same directory:
    financial_data_pipeline.py
    simulation_engine.py
    solvency_engine.py
    capital_optimizer.py
"""

from __future__ import annotations

# ── stdlib ──────────────────────────────────────────────────────────────────
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

# ── Suppress interactive display BEFORE importing matplotlib / modules ──────
# Using the 'Agg' non-interactive backend prevents plt.show() from opening
# any GUI window regardless of which downstream module calls it.  Must be
# set before any matplotlib import anywhere in the process.
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")                    # belt-and-suspenders — safe to call early
import matplotlib.pyplot as plt

# ── Numerical stack ─────────────────────────────────────────────────────────
import numpy as np

# ── Local modules (same directory) ──────────────────────────────────────────
# Each import is wrapped individually so a missing file produces a precise,
# actionable error message rather than a generic ImportError traceback.
def _guarded_import(module_name: str, class_name: str) -> type:
    """Import ``class_name`` from ``module_name``, exiting cleanly on failure."""
    try:
        import importlib
        mod = importlib.import_module(module_name)
        return getattr(mod, class_name)
    except ModuleNotFoundError:
        _root_logger.critical(
            "Cannot find '%s.py'.  Ensure it is in the same directory as main.py.",
            module_name,
        )
        sys.exit(1)
    except AttributeError:
        _root_logger.critical(
            "Module '%s' has no class '%s'.  Check the file for naming changes.",
            module_name, class_name,
        )
        sys.exit(1)


# =============================================================================
# Logging — configure ONCE here; all child modules inherit the same handlers
# =============================================================================
def _configure_logging() -> logging.Logger:
    """
    Set up a two-handler logging configuration:
      • StreamHandler  — INFO and above → stdout (clean pipeline progress)
      • FileHandler    — DEBUG and above → pipeline_run.log (full audit trail)
    """
    log_fmt  = "%(asctime)s  %(levelname)-8s  [%(name)s]  %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)          # capture everything at root level

    # Remove any handlers already attached by imported modules
    root.handlers.clear()

    # Console handler — INFO only (quiet enough for a CI/terminal run)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(log_fmt, datefmt=date_fmt))
    root.addHandler(console)

    # File handler — full DEBUG trace for post-run audit
    log_file = Path(__file__).parent / "pipeline_run.log"
    file_hdlr = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_hdlr.setLevel(logging.DEBUG)
    file_hdlr.setFormatter(logging.Formatter(log_fmt, datefmt=date_fmt))
    root.addHandler(file_hdlr)

    return logging.getLogger("main")


# Bootstrap the root logger before any module-level code in child imports runs
_root_logger = logging.getLogger("main.bootstrap")
logger = _configure_logging()

# =============================================================================
# Pipeline configuration — all tunable parameters in one place
# =============================================================================
# ── Market data ──────────────────────────────────────────────────────────────
TICKER          : str   = "^GSPC"        # S&P 500 index — proxy for broad equity market
DATA_START      : str   = "2019-01-01"   # 5-year history for calibration
DATA_END        : str   = "2023-12-31"   # end before simulation horizon begins

# ── Interest rate model (CIR) ────────────────────────────────────────────────
CIR_KAPPA       : float = 1.5            # mean reversion speed (~8-month half-life)
CIR_THETA       : float = 0.04           # long-run rate target (4 %)
CIR_SIGMA       : float = 0.08           # rate volatility
CIR_R0          : float = 0.03           # initial short rate (3 %, below equilibrium)

# ── Simulation grid ──────────────────────────────────────────────────────────
T_HORIZON       : float = 5.0            # years
STEPS           : int   = 1_260          # 252 trading days × 5 years
NUM_PATHS       : int   = 10_000         # Monte Carlo paths

# ── Balance sheet ────────────────────────────────────────────────────────────
S0              : float = 1_000.0        # initial asset value (normalised units)
FACE_VALUE      : float = 950.0          # fixed liability obligation at T
BASE_EQUITY_W   : float = 0.60           # base-case allocation for Stage 3 audit
CORRELATION     : float = -0.25          # equity-rate flight-to-quality correlation

# ── Optimisation ─────────────────────────────────────────────────────────────
RUIN_THRESHOLD  : float = 0.05           # max tolerated P[Ruin]  (5 %)
CONFIDENCE_LVL  : float = 0.95           # VaR / ES confidence level
WEIGHT_STEPS    : int   = 11             # 0 %, 10 %, …, 100 %

# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_PNG      : Path  = Path(__file__).parent / "final_solvency_frontier.png"
PNG_DPI         : int   = 180


# =============================================================================
# ASCII report helpers
# =============================================================================
_WIDTH = 70   # total width of the report box

def _box_line(content: str = "", char: str = "─") -> str:
    """Return a full-width box line, optionally with centred content."""
    if content:
        pad = _WIDTH - 2 - len(content)
        left  = pad // 2
        right = pad - left
        return f"│{' ' * left}{content}{' ' * right}│"
    return f"├{'─' * (_WIDTH - 2)}┤"


def _kv(label: str, value: str, indent: int = 2) -> str:
    """Return a formatted key-value row inside the report box."""
    gap = _WIDTH - 2 - indent - len(label) - len(value) - 2
    return f"│{' ' * indent}{label} {'·' * max(gap, 1)} {value}│"


def _section(title: str) -> str:
    """Return a section divider with a centred title."""
    return f"├{'─' * (_WIDTH - 2)}┤\n{_box_line(f'  {title}  ')}\n├{'─' * (_WIDTH - 2)}┤"


def _top_border()    -> str: return f"╔{'═' * (_WIDTH - 2)}╗"
def _bot_border()    -> str: return f"╚{'═' * (_WIDTH - 2)}╝"
def _solid_divider() -> str: return f"╠{'═' * (_WIDTH - 2)}╣"


def build_summary_report(
    ticker: str,
    data_start: str,
    data_end: str,
    hist_return: float,
    hist_vol: float,
    hist_skew: float,
    hist_kurt: float,
    cir_theta: float,
    cir_r0: float,
    num_paths: int,
    t_horizon: float,
    base_prob_ruin: float,
    base_equity_w: float,
    base_expected_nav: float,
    base_scr: float,
    opt_equity_w: Optional[float],
    opt_bond_w: Optional[float],
    opt_prob_ruin: Optional[float],
    opt_expected_nav: Optional[float],
    opt_es_95: Optional[float],
    opt_scr: Optional[float],
    ruin_threshold: float,
    elapsed_seconds: float,
) -> str:
    """
    Construct a formatted ASCII terminal report summarising all pipeline stages.

    Returns a single multi-line string — ready to pass directly to the logger
    or print().
    """
    def _pct(v: float) -> str:   return f"{v * 100:.2f} %"
    def _val(v: float) -> str:   return f"{v:,.2f}"
    def _flag(cond: bool) -> str: return "✓  PASS" if cond else "✗  FAIL"

    solvency_ok     = opt_prob_ruin is not None and opt_prob_ruin <= ruin_threshold
    surplus_label   = "Expected Risk-Adjusted Surplus"

    lines = [
        "",
        _top_border(),
        _box_line("STOCHASTIC SOLVENCY PIPELINE — FINAL REPORT"),
        _solid_divider(),

        # ── Stage 1: Historical calibration ──────────────────────────────────
        _section("STAGE 1 · Historical Market Data Calibration"),
        _kv("Ticker / index",          ticker),
        _kv("Calibration window",      f"{data_start}  →  {data_end}"),
        _box_line(),
        _kv("Annualised return  (μ)",  _pct(hist_return)),
        _kv("Annualised vol    (σ)",   _pct(hist_vol)),
        _kv("Return skewness",         f"{hist_skew:+.4f}"),
        _kv("Excess kurtosis",         f"{hist_kurt:.4f}  {'(fat tails)' if hist_kurt > 1 else '(near-normal)'}"),
        _box_line("↳  μ and σ used as GBM calibration inputs"),

        # ── Stage 2: Rate environment ─────────────────────────────────────────
        _section("STAGE 2 · CIR Interest Rate Environment"),
        _kv("Long-run rate  (θ)",      _pct(cir_theta)),
        _kv("Initial rate   (r₀)",     _pct(cir_r0)),
        _kv("Simulation horizon",      f"{t_horizon:.0f} years  /  {STEPS:,} daily steps"),
        _kv("Monte Carlo paths",       f"{num_paths:,}"),

        # ── Stage 3: Base-case solvency audit ─────────────────────────────────
        _section("STAGE 3 · Base-Case Solvency Audit  (pre-optimisation)"),
        _kv("Base equity allocation",  _pct(base_equity_w)),
        _kv("Base bond allocation",    _pct(1.0 - base_equity_w)),
        _box_line(),
        _kv("P[Ruin]  before optimisation",  _pct(base_prob_ruin)),
        _kv("Expected terminal NAV",         _val(base_expected_nav)),
        _kv("Solvency Capital Requirement",  _val(base_scr)),
        _kv("Regulatory threshold",          _pct(ruin_threshold)),
        _kv("Base-case compliance",  _flag(base_prob_ruin <= ruin_threshold)),

        # ── Stage 4: Optimal allocation ───────────────────────────────────────
        _section("STAGE 4 · Regulatory-Optimal Allocation"),
    ]

    if opt_equity_w is not None:
        lines += [
            _kv("Optimal equity weight",       _pct(opt_equity_w)),
            _kv("Optimal bond weight",         _pct(opt_bond_w or 0.0)),
            _box_line(),
            _kv("P[Ruin]  after optimisation", _pct(opt_prob_ruin or 0.0)),
            _kv("Ruin threshold",              _pct(ruin_threshold)),
            _kv("Regulatory compliance",       _flag(solvency_ok)),
            _box_line(),
            _kv(surplus_label,                 _val(opt_expected_nav or 0.0)),
            _kv("Expected Shortfall (ES 95 %)", _val(opt_es_95 or 0.0)),
            _kv("Solvency Capital Requirement", _val(opt_scr or 0.0)),
        ]
    else:
        lines += [
            _box_line("  ⚠  NO FEASIBLE ALLOCATION FOUND  "),
            _kv("Recommendation",
                "Increase S₀ or reduce face_value"),
        ]

    # ── Footer ────────────────────────────────────────────────────────────────
    lines += [
        _section("OUTPUT"),
        _kv("Optimisation dashboard saved to",  OUTPUT_PNG.name),
        _kv("Full debug log written to",        "pipeline_run.log"),
        _kv("Total pipeline elapsed time",      f"{elapsed_seconds:.1f} s"),
        f"╚{'═' * (_WIDTH - 2)}╝",
        "",
    ]

    return "\n".join(lines)


# =============================================================================
# Stage functions — each returns its primary artefact and logs its own timing
# =============================================================================

def run_stage_1(
    FinancialDataPipeline: type,
) -> tuple:
    """
    Stage 1: Download historical market data and compute annualised metrics.

    Returns
    -------
    tuple of (AnnualisedMetrics, float mu, float sigma)
        The dataclass and the two scalar parameters consumed by downstream stages.
    """
    logger.info("━━━  STAGE 1 / 4 — Historical Market Data  ━━━")
    t0 = time.perf_counter()

    pipeline = FinancialDataPipeline(
        ticker=TICKER,
        start_date=DATA_START,
        end_date=DATA_END,
    )
    pipeline.download_prices()
    pipeline.calculate_log_returns()
    metrics = pipeline.calculate_annualized_metrics()

    # Extract the two calibration scalars used by the GBM in later stages
    calibrated_mu    = metrics.mean_return   # annualised mean log return
    calibrated_sigma = metrics.volatility    # annualised volatility

    elapsed = time.perf_counter() - t0
    logger.info(
        "Stage 1 complete in %.2f s — μ=%.4f  σ=%.4f  "
        "skew=%.4f  kurt=%.4f",
        elapsed, calibrated_mu, calibrated_sigma,
        metrics.skewness, metrics.excess_kurtosis,
    )
    return metrics, calibrated_mu, calibrated_sigma


def run_stage_2(
    CIRSimulator: type,
) -> object:
    """
    Stage 2: Simulate CIR interest rate paths.

    Returns
    -------
    CIRSimulator
        Fully-run simulator instance with .paths and .time_grid populated.
    """
    logger.info("━━━  STAGE 2 / 4 — CIR Interest Rate Simulation  ━━━")
    t0 = time.perf_counter()

    cir = CIRSimulator(
        kappa=CIR_KAPPA,
        theta=CIR_THETA,
        sigma=CIR_SIGMA,
        r0=CIR_R0,
        T=T_HORIZON,
        steps=STEPS,
    )
    cir.simulate_paths(num_paths=NUM_PATHS)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Stage 2 complete in %.2f s — %d paths × %d steps generated",
        elapsed, NUM_PATHS, STEPS,
    )
    return cir


def run_stage_3(
    SolvencyEngine: type,
    cir: object,
    calibrated_mu: float,
    calibrated_sigma: float,
) -> tuple:
    """
    Stage 3: Build the base-case stochastic balance sheet.

    Uses the historically calibrated μ / σ from Stage 1 and the CIR paths
    from Stage 2 at a fixed 60 / 40 equity-bond split.

    Returns
    -------
    tuple of (SolvencyEngine instance, SolvencyMetrics)
    """
    logger.info("━━━  STAGE 3 / 4 — Base-Case Solvency Audit  ━━━")
    t0 = time.perf_counter()

    engine = SolvencyEngine(
        rate_matrix=cir.paths,           # type: ignore[union-attr]
        time_grid=cir.time_grid,         # type: ignore[union-attr]
        mu=calibrated_mu,
        market_sigma=calibrated_sigma,
        S0=S0,
        face_value=FACE_VALUE,
        correlation=CORRELATION,
        seed=42,
    )
    engine.run()
    base_metrics = engine.calculate_solvency_metrics(
        confidence_level=CONFIDENCE_LVL
    )

    elapsed = time.perf_counter() - t0
    logger.info(
        "Stage 3 complete in %.2f s — base P[Ruin]=%.2f%%  "
        "E[NAV]=%.2f  CAR=%.4fx",
        elapsed,
        base_metrics.prob_of_ruin * 100,
        base_metrics.expected_nav,
        base_metrics.capital_adequacy_ratio,
    )
    return engine, base_metrics


def run_stage_4(
    CapitalOptimizer: type,
    cir: object,
    calibrated_mu: float,
    calibrated_sigma: float,
) -> tuple:
    """
    Stage 4: Run the full allocation optimisation sweep and save the
    visualisation dashboard to disk.

    The plot() call passes the output path directly — matplotlib is running
    on the Agg backend so plt.show() is effectively a no-op even if called
    internally by the method.

    Returns
    -------
    tuple of (CapitalOptimizer instance, OptimizationResults)
    """
    logger.info("━━━  STAGE 4 / 4 — Capital Optimisation Sweep  ━━━")
    t0 = time.perf_counter()

    optimizer = CapitalOptimizer(
        cir_simulator=cir,
        mu=calibrated_mu,
        market_sigma=calibrated_sigma,
        S0=S0,
        face_value=FACE_VALUE,
        correlation=CORRELATION,
        ruin_threshold=RUIN_THRESHOLD,
        confidence_level=CONFIDENCE_LVL,
        seed=42,
    )

    # Run the full 0 % → 100 % sweep
    results = optimizer.evaluate_allocations(weight_steps=WEIGHT_STEPS)

    sweep_elapsed = time.perf_counter() - t0
    logger.info(
        "Optimisation sweep complete in %.2f s — %d weights evaluated",
        sweep_elapsed, WEIGHT_STEPS,
    )

    # ── Generate and save the PNG dashboard ──────────────────────────────────
    logger.info("Rendering optimisation dashboard → %s", OUTPUT_PNG)
    render_t0 = time.perf_counter()

    # Pass save_path so the method writes the file; plt.show() is a no-op on Agg
    fig = optimizer.plot(
        figsize=(15, 11),
        save_path=str(OUTPUT_PNG),
    )

    # Explicitly close the figure to release memory (important in batch runs)
    plt.close(fig)

    render_elapsed = time.perf_counter() - render_t0
    logger.info(
        "Dashboard saved to %s  (%.2f s,  %d DPI)",
        OUTPUT_PNG, render_elapsed, PNG_DPI,
    )

    # Re-save at the requested DPI using the already-written file
    # (optimizer.plot() uses its own hard-coded dpi=150; we override here)
    if OUTPUT_PNG.exists():
        # Reload and re-save at the target DPI for the deliverable
        import matplotlib.image as mpimg
        img = mpimg.imread(str(OUTPUT_PNG))
        fig2, ax = plt.subplots(figsize=(15, 11))
        ax.imshow(img)
        ax.axis("off")
        fig2.savefig(
            str(OUTPUT_PNG),
            dpi=PNG_DPI,
            bbox_inches="tight",
            pad_inches=0,
        )
        plt.close(fig2)
        logger.info(
            "Final PNG re-saved at %d DPI  (%s,  %.1f KB)",
            PNG_DPI,
            OUTPUT_PNG.name,
            OUTPUT_PNG.stat().st_size / 1024,
        )

    total_elapsed = time.perf_counter() - t0
    logger.info(
        "Stage 4 total elapsed %.2f s", total_elapsed
    )
    return optimizer, results


# =============================================================================
# Master orchestration function
# =============================================================================
def run_pipeline() -> None:
    """
    Execute the complete four-stage stochastic solvency pipeline.

    Stage 1 — Historical calibration  (FinancialDataPipeline)
    Stage 2 — Rate simulation          (CIRSimulator)
    Stage 3 — Base-case audit          (SolvencyEngine)
    Stage 4 — Capital optimisation     (CapitalOptimizer)

    On completion, prints a formatted ASCII summary to stdout and
    writes the optimisation dashboard to ``final_solvency_frontier.png``.
    """
    pipeline_start = time.perf_counter()

    logger.info("=" * 68)
    logger.info("  STOCHASTIC SOLVENCY PIPELINE  —  STARTING")
    logger.info("  Ticker: %s   T=%.0f yr   Paths=%d   Ruin≤%.0f%%",
                TICKER, T_HORIZON, NUM_PATHS, RUIN_THRESHOLD * 100)
    logger.info("=" * 68)

    # ── Dynamic imports (fail fast with clear messages) ───────────────────────
    FinancialDataPipeline = _guarded_import("financial_data_pipeline", "FinancialDataPipeline")
    CIRSimulator          = _guarded_import("simulation_engine",        "CIRSimulator")
    SolvencyEngine        = _guarded_import("solvency_engine",          "SolvencyEngine")
    CapitalOptimizer      = _guarded_import("capital_optimizer",        "CapitalOptimizer")

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    hist_metrics, calibrated_mu, calibrated_sigma = run_stage_1(FinancialDataPipeline)

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    cir = run_stage_2(CIRSimulator)

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    _engine, base_metrics = run_stage_3(
        SolvencyEngine, cir, calibrated_mu, calibrated_sigma
    )

    # ── Stage 4 ───────────────────────────────────────────────────────────────
    _optimizer, opt_results = run_stage_4(
        CapitalOptimizer, cir, calibrated_mu, calibrated_sigma
    )

    # ── Assemble terminal report ───────────────────────────────────────────────
    total_elapsed = time.perf_counter() - pipeline_start

    opt = opt_results.optimal   # may be None if no weight satisfies the constraint

    report = build_summary_report(
        ticker           = TICKER,
        data_start       = DATA_START,
        data_end         = DATA_END,
        hist_return      = hist_metrics.mean_return,
        hist_vol         = hist_metrics.volatility,
        hist_skew        = hist_metrics.skewness,
        hist_kurt        = hist_metrics.excess_kurtosis,
        cir_theta        = CIR_THETA,
        cir_r0           = CIR_R0,
        num_paths        = NUM_PATHS,
        t_horizon        = T_HORIZON,
        base_prob_ruin   = base_metrics.prob_of_ruin,
        base_equity_w    = BASE_EQUITY_W,
        base_expected_nav= base_metrics.expected_nav,
        base_scr         = base_metrics.es_nav_95,          # ES as conservative SCR proxy
        opt_equity_w     = opt.equity_weight          if opt else None,
        opt_bond_w       = opt.bond_weight            if opt else None,
        opt_prob_ruin    = opt.prob_of_ruin           if opt else None,
        opt_expected_nav = opt.expected_nav           if opt else None,
        opt_es_95        = opt.expected_shortfall_95  if opt else None,
        opt_scr          = opt.solvency_capital_requirement if opt else None,
        ruin_threshold   = RUIN_THRESHOLD,
        elapsed_seconds  = total_elapsed,
    )

    # Print to stdout via the logger so it also lands in the log file
    logger.info(report)

    # ── Also echo the optimisation table directly ─────────────────────────────
    logger.info(opt_results.summary_table())

    logger.info(
        "Pipeline finished in %.1f s.  Output: %s",
        total_elapsed, OUTPUT_PNG,
    )


# =============================================================================
# Entry point
# =============================================================================
if __name__ == "__main__":
    run_pipeline()