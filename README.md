![Asset Allocation & Capital Optimization Frontier](https://github.com/johnc1108/Stochastic-Solvency-Optimization-Engine/blob/main/final_solvency_frontier.png?raw=true)
# Stochastic Solvency & Capital Optimization Engine

An end-to-end quantitative risk management platform built to model institutional balance sheet solvency under joint equity market risk and stochastic macro interest rate regimes. The system utilizes a 10,000-path Monte Carlo engine to calculate capital adequacy requirements and optimize asset allocation strategies against strict regulatory ruin constraints.

---

## 🏛️ System Architecture

The platform is designed using a modular, decoupled architecture, separating empirical data calibration, stochastic path generation, balance sheet evaluation, and portfolio optimization:

1. **Historical Data Calibration (`data_pipeline.py`)**
   - Automatically ingests real market data (e.g., S&P 500 index) using an API wrapper.
   - Computes statistical moments to explicitly capture non-Gaussian empirical distribution behaviors, recording an empirical **Excess Kurtosis of 14.30** (heavy fat tails) and a negative return skewness.

2. **Stochastic Rate Engine (`simulation_engine.py`)**
   - Implements a vectorized **Cox-Ingersoll-Ross (CIR)** Stochastic Differential Equation (SDE) model.
   - Discretized via the **Euler-Maruyama method** using NumPy matrix operations to simulate 10,000 parallel short-rate paths simultaneously, enforcing non-negative constraints.

3. **Balance Sheet Solvency Audit (`solvency_engine.py`)**
   - Pairs a **Geometric Brownian Motion (GBM)** asset portfolio calibrated to historical equity parameters against long-term corporate liabilities.
   - Calculates the dynamic present value of liabilities across time steps by applying path-dependent stochastic discounting from the CIR engine.

4. **Asset Allocation Optimizer (`capital_optimizer.py`)**
   - Executes a comprehensive multi-asset frontier sweep (0% to 100% equity weights).
   - Dynamically calculates the **Solvency Capital Requirement (SCR)** buffer penalty based on the 95th percentile Value at Risk ($\text{VaR}_{95\%}$) and Expected Shortfall ($\text{ES}_{95\%}$).

5. **Master Pipeline Orchestrator (`main.py`)**
   - Serves as the unified production interface. 
   - Handles data hand-offs between modules, logs pipeline stages via standard Python logging, and exports the high-resolution visualization dashboard directly to disk.

---

## 📊 Core Quantitative Findings

- **The Danger of Naive Asset Allocation:** A non-optimized, high-equity allocation regime exposes the balance sheet to severe equity downturns, resulting in an institutional Probability of Ruin exceeding acceptable regulatory baselines. 
- **The Exploding Capital Penalty:** As allocation weights shift heavily toward volatile equities, the outcome variance increases exponentially, causing the regulator-enforced Solvency Capital Requirement (SCR) to trigger and spike sharply to absorb tail-risk.
- - **The Optimal Regulatory Sweet Spot:** The optimizer identified that a balanced mix of **50% Equities and 50% CIR-linked bonds** (marked by the blue star) represents the maximum efficiency frontier. This portfolio successfully maximizes the expected asset surplus to **608.9 units** while maintaining a **Probability of Ruin of exactly 3.02%**—fully complying with strict regulatory thresholds ($P[\text{Ruin}] \le 5\%$) without crossing into the dangerous infeasible risk zone.

---

## 🚀 Environment Setup & Execution

### Prerequisites
- Python 3.14 (64-bit architecture recommended for high-performance vectorized operations)
- Required Packages: `pandas`, `numpy`, `matplotlib`, `yfinance`

### Quick Start
Clone this repository to your local directory, open your terminal inside the directory, and execute the following commands:

```bash
# 1. Activate your virtual environment
venv\Scripts\activate

# 2. Execute the entire end-to-end quantitative pipeline
python main.py