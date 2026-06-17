"""
financial_data_pipeline.py
--------------------------
A production-grade pipeline for downloading, transforming, and analysing
historical equity/index price data.

Dependencies
------------
    pip install yfinance pandas numpy scipy matplotlib

Usage
-----
    pipeline = FinancialDataPipeline(ticker="AAPL",
                                     start_date="2020-01-01",
                                     end_date="2024-12-31")
    pipeline.download_prices()
    pipeline.calculate_log_returns()
    metrics = pipeline.calculate_annualized_metrics()
    pipeline.plot()
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

# ---------------------------------------------------------------------------
# Module-level configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR: int = 252


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass
class AnnualisedMetrics:
    """Annualised descriptive statistics for a log-return series."""

    mean_return: float
    volatility: float
    skewness: float
    excess_kurtosis: float

    def __str__(self) -> str:  # pragma: no cover
        return (
            f"Annualised Metrics\n"
            f"  Mean Return     : {self.mean_return:>10.4%}\n"
            f"  Volatility      : {self.volatility:>10.4%}\n"
            f"  Skewness        : {self.skewness:>10.4f}\n"
            f"  Excess Kurtosis : {self.excess_kurtosis:>10.4f}"
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class FinancialDataPipeline:
    """
    End-to-end pipeline for historical price data analysis.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol, e.g. ``"AAPL"`` or ``"^GSPC"``.
    start_date : str
        Inclusive start date in ``YYYY-MM-DD`` format.
    end_date : str
        Inclusive end date in ``YYYY-MM-DD`` format.

    Attributes
    ----------
    prices : pd.Series or None
        Adjusted closing prices after :meth:`download_prices` is called.
    log_returns : pd.Series or None
        Daily log returns after :meth:`calculate_log_returns` is called.

    Examples
    --------
    >>> pipe = FinancialDataPipeline("AAPL", "2022-01-01", "2024-12-31")
    >>> pipe.download_prices()
    >>> pipe.calculate_log_returns()
    >>> metrics = pipe.calculate_annualized_metrics()
    >>> print(metrics)
    >>> pipe.plot()
    """

    def __init__(self, ticker: str, start_date: str, end_date: str) -> None:
        self.ticker: str = ticker.upper().strip()
        self.start_date: str = start_date
        self.end_date: str = end_date

        self.prices: Optional[pd.Series] = None
        self.log_returns: Optional[pd.Series] = None

        logger.info(
            "Pipeline initialised — ticker=%s  start=%s  end=%s",
            self.ticker,
            self.start_date,
            self.end_date,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _require_prices(self) -> None:
        """Raise :class:`RuntimeError` if prices have not been downloaded."""
        if self.prices is None or self.prices.empty:
            raise RuntimeError(
                "No price data available. Call `download_prices()` first."
            )

    def _require_returns(self) -> None:
        """Raise :class:`RuntimeError` if log returns have not been computed."""
        if self.log_returns is None or self.log_returns.empty:
            raise RuntimeError(
                "No return data available. Call `calculate_log_returns()` first."
            )

    # ------------------------------------------------------------------
    # Step 1 — Download
    # ------------------------------------------------------------------
    def download_prices(self) -> pd.Series:
        """
        Download adjusted closing prices from Yahoo Finance.

        The method stores the result in :attr:`prices` and returns it.

        Returns
        -------
        pd.Series
            A time-indexed series of adjusted closing prices.

        Raises
        ------
        ValueError
            If no data is returned for the given ticker / date range.
        """
        logger.info("Downloading data for %s …", self.ticker)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw: pd.DataFrame = yf.download(
                self.ticker,
                start=self.start_date,
                end=self.end_date,
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )

        if raw.empty:
            raise ValueError(
                f"yfinance returned no data for ticker='{self.ticker}' "
                f"between {self.start_date} and {self.end_date}. "
                "Check the symbol and date range."
            )

        close: pd.Series = raw["Close"].dropna()
        close.name = self.ticker

        logger.info(
            "Downloaded %d trading days  (%s → %s)",
            len(close),
            close.index[0].date(),
            close.index[-1].date(),
        )

        self.prices = close
        return self.prices

    # ------------------------------------------------------------------
    # Step 2 — Log returns
    # ------------------------------------------------------------------
    def calculate_log_returns(self) -> pd.Series:
        """
        Compute daily log returns from the stored price series.

        Log returns are defined as :math:`r_t = \\ln(P_t / P_{t-1})`.
        The first observation (NaN) is dropped automatically.

        Returns
        -------
        pd.Series
            A time-indexed series of daily log returns.

        Raises
        ------
        RuntimeError
            If :meth:`download_prices` has not been called yet.
        """
        self._require_prices()

        log_rets: pd.Series = np.log(self.prices / self.prices.shift(1)).dropna()
        log_rets.name = f"{self.ticker}_log_return"

        logger.info(
            "Computed %d daily log returns  (mean=%.6f, std=%.6f)",
            len(log_rets),
            log_rets.mean(),
            log_rets.std(ddof=1),
        )

        self.log_returns = log_rets
        return self.log_returns

    # ------------------------------------------------------------------
    # Step 3 — Annualised metrics
    # ------------------------------------------------------------------
    def calculate_annualized_metrics(self) -> AnnualisedMetrics:
        """
        Derive annualised descriptive statistics from the daily log-return series.

        Annualisation conventions
        ~~~~~~~~~~~~~~~~~~~~~~~~~
        * **Mean return** — scaled by ``TRADING_DAYS_PER_YEAR`` (252).
        * **Volatility** — scaled by ``sqrt(TRADING_DAYS_PER_YEAR)``.
        * **Skewness** and **Excess kurtosis** — dimensionless; *not* rescaled.

        Returns
        -------
        AnnualisedMetrics
            Dataclass holding the four metrics.

        Raises
        ------
        RuntimeError
            If :meth:`calculate_log_returns` has not been called yet.
        """
        self._require_returns()

        r: np.ndarray = self.log_returns.to_numpy()

        ann_mean: float = float(r.mean() * TRADING_DAYS_PER_YEAR)
        ann_vol: float = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))

        # scipy.stats uses the Fisher definition (excess kurtosis, normal → 0)
        skew: float = float(stats.skew(r, bias=False))
        kurt: float = float(stats.kurtosis(r, fisher=True, bias=False))

        metrics = AnnualisedMetrics(
            mean_return=ann_mean,
            volatility=ann_vol,
            skewness=skew,
            excess_kurtosis=kurt,
        )

        logger.info("Annualised metrics computed:\n%s", metrics)
        return metrics

    # ------------------------------------------------------------------
    # Step 4 — Visualisation
    # ------------------------------------------------------------------
    def plot(
        self,
        figsize: tuple[int, int] = (14, 10),
        bins: int = 60,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Render a two-panel diagnostic chart.

        **Top panel** — Historical adjusted closing price with a 50-day and
        200-day simple moving average overlay.

        **Bottom panel** — Histogram of daily log returns with a fitted normal
        density for visual comparison.

        Parameters
        ----------
        figsize : tuple[int, int], optional
            Overall figure dimensions in inches (width, height). Default ``(14, 10)``.
        bins : int, optional
            Number of histogram bins. Default ``60``.
        save_path : str, optional
            If provided, the figure is saved to this file path (e.g.
            ``"aapl_analysis.png"``). Supported formats depend on your
            matplotlib back-end.

        Returns
        -------
        matplotlib.figure.Figure
            The rendered figure object (useful for embedding in notebooks).

        Raises
        ------
        RuntimeError
            If prices or log returns are not yet available.
        """
        self._require_prices()
        self._require_returns()

        metrics: AnnualisedMetrics = self.calculate_annualized_metrics()

        fig, axes = plt.subplots(2, 1, figsize=figsize)
        fig.suptitle(
            f"{self.ticker}  |  {self.start_date} to {self.end_date}",
            fontsize=15,
            fontweight="bold",
            y=0.98,
        )

        # ── Panel 1: Price history ──────────────────────────────────────────
        ax1: plt.Axes = axes[0]
        ax1.plot(self.prices.index, self.prices.values, color="#1f77b4",
                 linewidth=1.2, label="Adj. Close", zorder=3)

        for window, colour, ls in ((50, "#ff7f0e", "--"), (200, "#2ca02c", "-.")):
            if len(self.prices) >= window:
                sma = self.prices.rolling(window).mean()
                ax1.plot(sma.index, sma.values, color=colour, linewidth=1.0,
                         linestyle=ls, label=f"{window}-day SMA", alpha=0.85)

        ax1.set_ylabel("Price (USD)", fontsize=11)
        ax1.set_title("Historical Adjusted Closing Price", fontsize=12)
        ax1.legend(fontsize=9, framealpha=0.7)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.tick_params(axis="x", rotation=20)

        # ── Panel 2: Return distribution ────────────────────────────────────
        ax2: plt.Axes = axes[1]
        ret_vals: np.ndarray = self.log_returns.to_numpy()

        ax2.hist(
            ret_vals,
            bins=bins,
            density=True,
            color="#1f77b4",
            alpha=0.65,
            edgecolor="white",
            linewidth=0.4,
            label="Empirical",
            zorder=2,
        )

        # Fitted normal overlay
        mu_d, sigma_d = ret_vals.mean(), ret_vals.std(ddof=1)
        x_grid = np.linspace(ret_vals.min(), ret_vals.max(), 400)
        ax2.plot(
            x_grid,
            stats.norm.pdf(x_grid, mu_d, sigma_d),
            color="#d62728",
            linewidth=2.0,
            label="Normal fit",
            zorder=3,
        )

        # Vertical zero line
        ax2.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)

        stats_text = (
            f"Ann. Return : {metrics.mean_return:>7.2%}\n"
            f"Ann. Vol    : {metrics.volatility:>7.2%}\n"
            f"Skewness    : {metrics.skewness:>7.3f}\n"
            f"Exc. Kurt.  : {metrics.excess_kurtosis:>7.3f}"
        )
        ax2.text(
            0.975, 0.95, stats_text,
            transform=ax2.transAxes,
            fontsize=9,
            verticalalignment="top",
            horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                      edgecolor="grey", alpha=0.85),
            family="monospace",
        )

        ax2.set_xlabel("Daily Log Return", fontsize=11)
        ax2.set_ylabel("Density", fontsize=11)
        ax2.set_title("Distribution of Daily Log Returns", fontsize=12)
        ax2.legend(fontsize=9, framealpha=0.7)
        ax2.grid(True, linestyle=":", alpha=0.5)

        plt.tight_layout(rect=[0, 0, 1, 0.97])

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Figure saved → %s", save_path)

        plt.show()
        return fig


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pipeline = FinancialDataPipeline(
        ticker="^GSPC",
        start_date="2020-01-01",
        end_date="2024-12-31",
    )

    pipeline.download_prices()
    pipeline.calculate_log_returns()

    metrics: AnnualisedMetrics = pipeline.calculate_annualized_metrics()
    print(metrics)

    pipeline.plot()