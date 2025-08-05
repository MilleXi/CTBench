<div align= "center">
  <h1> CTBench: Cryptocurrency Time Series Generation Benchmark </h1>
</div>

This repository presents CTBench, the first comprehensive Time Series Generation benchmark tailored for the cryptocurrency domain. Thank you for your interest!


<p align="center">
<img src="https://github.com/MilleXi/CTBench/blob/main/figures/ranking.png" alt="drawing" width="600"/>
</p>


---

## Overview of CTBench

![Overall Architecture of CTBench](https://github.com/MilleXi/CTBench/blob/main/figures/overall_architecture.png))




## 🚀 Getting Started

### 1. Environment Setup

We recommend using `conda`:

```bash
conda create -n ctbench python=3.11
conda activate ctbench
pip install -r requirements.txt
```

### 2. Configuration

Edit the file: `config/config.yaml`

Key configuration sections:

```yaml
api:
data:
model:
cuda:
predictive_utility: 
statistical_arbitrage:
evaluation:
```

---

## 🧠 Strategy Modules

### 1. Predictive Utility (`predictive_utility.py`)

> Evaluate **how well the generated synthetic data** supports predictive alpha modeling and trading.

* Trains XGBoost on features extracted from synthetic data.
* Predicts log returns and simulates trading strategies.
* Logs IC (Information Coefficient), IR (Information Ratio), and other performance metrics.
* Saves predictions and equity curves.

Key config entries:

* `predictive_utility.do_predictive_utility`: enable this module
* `predictive_utility.strategy`: choose trading strategy (`long_only_20`, `long_short_50`, etc.)
* `predictive_utility.use_fee`: whether to simulate transaction costs

### 2. Statistical Arbitrage (`statistical_arbitrage.py`)

> Tests the ability to reconstruct residuals and **generate tradeable mean-reverting signals**.

* Uses your model to reconstruct real returns.
* Fits OU (Ornstein-Uhlenbeck) model with jump risk.
* Calculates **S-scores** and makes long/short decisions.
* Tracks portfolio equity over time.

Key config entries:

* `statistical_arbitrage.do_statistical_arbitrage`: enable this module
* `statistical_arbitrage.use_fee`: whether to include transaction costs

### 3. Evaluation (`evaluate.py`)

> Analyze performance using standard financial metrics.

* Automatically loads curve files from trading modules.
* Supports **yearly** or **full-period** evaluation.
* Outputs metrics:

  * CAGR (Compound Annual Growth Rate)
  * Sharpe Ratio
  * Max Drawdown
  * VaR (Value at Risk)
  * ES (Expected Shortfall)
  * MSE / MAE/ IC / IR (for predictive tasks)

Config entries:

* `evaluation.do_evaluation`: run after strategies complete
* `evaluation.evaluate_by_year`: yearly vs aggregate
* `evaluation.file_pattern`: filter curve files
* `evaluation.curves_directory`: location of equity curves

---

## ⚙️ Running CTBench

To run strategies defined in your config:

```bash
python main.py
```

This will:

* Load `config/config.yaml`
* Execute `predictive_utility`, `statistical_arbitrage`, or both
* Run evaluation if enabled

---

## 🧩 Creating a Custom Model

1. Add a new file in `model/`, e.g. `model/mymodel.py`
2. Define a class `MyModelModel` with the required interface:

```python
class MyModelModel(nn.Module):
    def __init__(self, window_size, num_features, device, scaler, **kwargs): ...
    def fit(self, windows, num_features): ...
    def generate(self, num_samples): ...
    def reconstruct_single_window(self, window_tensor): ...
    def compute_windowed_residuals_for_training(self, data): ...
```

3. Set `model.name: mymodel` in `config/config.yaml`.

---

## 📂 Output Structure

* `equity_curves/`: strategy performance CSVs
* `xgboost_predictions/`: predictive regression results
* `feature_importances/`: saved XGBoost feature importances
* `performance_logs/`: TensorBoard logs (optional)


