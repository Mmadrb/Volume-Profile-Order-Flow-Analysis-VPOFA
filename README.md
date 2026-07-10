# VPOFA V8: Production-Grade ML Trading System

> **Advanced machine learning framework for cryptocurrency perpetual futures trading.**
> v8.0.0 — Featuring full live/paper execution, security hardening, and high-fidelity backtesting.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENSE)

> ⚠️ **RISK WARNING**: Trading cryptocurrency perpetual futures involves substantial risk of loss. This software is provided for research and educational purposes only. Past performance does not guarantee future results. Never trade with money you cannot afford to lose.

---

## 🚀 Overview

**VPOFA V8** (Volume Profile Order Flow Analysis) is a sophisticated, modular algorithmic trading system built for the cryptocurrency perpetual futures market. It integrates advanced machine learning (CatBoost, DeepLOB, Informer) with a robust execution engine and professional-grade risk management.

The system is designed for four operational modes:
- **Research**: Strategy development and backtesting on historical data.
- **Paper**: Real-time simulation against live market data without financial risk.
- **Testnet**: Live execution on exchange testnets.
- **Live**: Production trading with real capital (requires explicit confirmation).

---

## ✨ Key Features

### 🧠 Advanced Machine Learning
- **Multi-Model Support**: Includes CatBoost, DeepLOB, Informer, N-BEATS, PatchTST, and TFT.
- **Causal Feature Engineering**: Rolling volume profiles, order flow imbalance, and CVD features without look-ahead bias.
- **Model Governance**: Checksummed model files, automated model cards, and drift-triggered retraining.
- **Explainable AI (XAI)**: SHAP and LIME integration for interpreting model decisions.

### ⚡ Professional Execution Engine
- **Smart Order Router (SOR)**: Intelligent venue selection and order splitting.
- **Broker Adapters**: Native support for Binance, Bybit, OKX, Alpaca, IBKR, MT5, and Oanda.
- **Idempotency**: Client Order IDs (COID) prevent duplicate submissions.
- **Reconciliation**: Continuous alignment between internal ledger and exchange state.

### 🛡️ Institutional-Grade Risk Management
- **Emergency Kill Switch**: Immediate order cancellation and position flattening.
- **Circuit Breakers**: Drawdown-based halts (daily, weekly, trailing).
- **Position Sizing**: Regime-conditioned Kelly sizing and volatility-adjusted exposure.
- **Stress Testing**: Monte Carlo simulations and Value-at-Risk (VaR) analysis.

### 📊 Observability & MLOps
- **Structured Logging**: JSON-based logging for easy ingestion.
- **Audit Trails**: Immutable append-only logs for every trade event.
- **Monitoring**: Prometheus-style metrics and real-time monitor CLI.
- **CI/CD**: Integrated GitHub Actions for automated testing and deployment.

---

## 🛠️ Technologies Used

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Machine Learning** | CatBoost, Scikit-Learn, Optuna, ONNX |
| **Data Processing** | Pandas, NumPy, PyArrow, SciPy |
| **Trading Connectivity** | CCXT, Alpaca-Trade-API, MetaTrader5 |
| **Infrastructure** | Redis, SQLite, S3, Docker, Kubernetes |
| **Observability** | Structlog, Prometheus, MLflow |

---

## 📂 Project Structure

```text
vpofa6_v8/
├── application/          # Command handlers and services
├── domain/               # Core business logic and entities
├── drift/                # Data and performance drift detection
├── ensemble/             # Model stacking and weighting logic
├── execution/            # Order routing and broker adapters
├── feature_store/        # Offline/Online feature management
├── infrastructure/       # Database, Cache, and Storage implementations
├── ml/                   # Model architectures (DeepLOB, Informer, etc.)
├── mlops/                # CI/CD, Docker, and K8s manifests
├── model_registry/       # Model versioning and bias auditing
├── orderflow/            # CVD, Footprint, and LOB analysis
├── risk/                 # Portfolio risk and stress testing
├── rl/                   # Reinforcement Learning environments
└── xai/                  # Explainability (SHAP, LIME)
```

---

## 📥 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Mmadrb/Volume-Profile-Order-Flow-Analysis-VPOFA.git
   cd Volume-Profile-Order-Flow-Analysis-VPOFA
   ```

2. **Set up a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

---

## 🚀 How to Run It

To get the system up and running quickly, follow these steps:

### 1. Environment Setup
Ensure you have Python 3.11+ installed. It is highly recommended to use a virtual environment.
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Configuration
Copy the template environment file and fill in your details:
```bash
cp .env.example .env
```
Key configurations to set in `.env`:
- `VPOFA6_MODE`: Choose between `research`, `paper`, `testnet`, or `live`.
- `EXCHANGE_API_KEY` & `EXCHANGE_SECRET`: Required for `testnet` and `live` modes.

### 3. Execution Modes

#### A. Research & Backtesting (No API Keys Required)
Run a full pipeline on synthetic data to verify the installation:
```bash
vpofa6 --symbol BTC/USDT --timeframe 1h --bars 1000
```
Run a detailed backtest on historical data:
```bash
vpofa6 backtest --symbol BTC/USDT --timeframe 1h --bars 5000 --v8
```

#### B. Paper Trading (Live Data, Simulated Orders)
Simulate trading against real-time market data without risking capital:
```bash
vpofa6-paper --exchange binance --symbols BTC/USDT,ETH/USDT --timeframe 1h
```

#### C. Live Trading (Real Capital)
> ⚠️ **Caution**: This will execute real trades. Ensure you have tested your strategy in Paper mode first.
```bash
# Set VPOFA6_CONFIRM_LIVE_TRADING=yes in your .env
vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h --live
```

---

## 📖 Usage

### Research & Training
```bash
# Run the pipeline on synthetic data
vpofa6 --symbol BTC/USDT --timeframe 1h --bars 3000

# Train a new model
vpofa6 train --symbol BTC/USDT --timeframe 1h --live
```

### Backtesting
```bash
# Run a high-fidelity backtest
vpofa6 backtest --symbol BTC/USDT --timeframe 1h --bars 5000 --v8 --use-historical-funding
```

### Live Trading
```bash
# 1. Setup your environment variables
cp .env.example .env
# Edit .env with your API keys and trading preferences

# 2. Start live trading (Paper mode by default)
vpofa6-live --exchange binance --symbols BTC/USDT --timeframe 1h
```

---

## ⚙️ Configuration

The system is configured via environment variables or a `.env` file. Key variables include:
- `VPOFA6_MODE`: `research`, `paper`, `testnet`, or `live`.
- `VPOFA6_CONFIRM_LIVE_TRADING`: Set to `yes` to enable real money trading.
- `EXCHANGE_API_KEY` / `EXCHANGE_SECRET`: Your exchange credentials.

---

## 🗺️ Roadmap & Future Plans

The VPOFA project is continuously evolving. Here is what we have planned for the future:

### Phase 1: Enhanced Intelligence (Short-term)
- [ ] **Sentiment Analysis**: Integration of social media and news sentiment features.
- [ ] **Reinforcement Learning (RL)**: Advanced RL agents for dynamic position sizing and execution.
- [ ] **Hyperparameter Auto-Tuning**: Integration with Optuna for automated model optimization.

### Phase 2: Institutional Connectivity (Medium-term)
- [ ] **DEX Support**: Integration with decentralized exchanges (e.g., dYdX, Hyperliquid).
- [ ] **Low-Latency C++ Core**: Rewriting critical path execution modules in C++ for ultra-low latency.
- [ ] **FIX Protocol Support**: Native FIX integration for institutional liquidity providers.

### Phase 3: Advanced Analytics (Long-term)
- [ ] **Multi-Asset Support**: Extending the framework to Equities, Forex, and Commodities.
- [ ] **Web Dashboard**: A real-time monitoring and strategy management web interface.
- [ ] **Decentralized Model Governance**: Using blockchain for verifiable model training and performance audits.

---

## 📜 License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

We welcome contributions from the community! Whether you are fixing a bug, adding a new feature, or improving documentation, your help is appreciated.

### How to Contribute

1.  **Fork the Repository**: Create your own fork of the project to work on.
2.  **Clone the Fork**:
    ```bash
    git clone https://github.com/YOUR_USERNAME/Volume-Profile-Order-Flow-Analysis-VPOFA.git
    ```
3.  **Create a Branch**: Use a descriptive name for your branch:
    ```bash
    git checkout -b feature/your-feature-name
    ```
4.  **Make Your Changes**: Ensure your code follows the project's style and includes necessary tests.
5.  **Commit Your Changes**:
    ```bash
    git commit -m "Add a brief description of your changes"
    ```
6.  **Push to Your Fork**:
    ```bash
    git push origin feature/your-feature-name
    ```
7.  **Submit a Pull Request**: Open a PR against the `master` branch of the main repository.

### Areas for Improvement
- **New Exchange Adapters**: Help us support more venues.
- **ML Models**: Integrate new architectures or improve existing ones.
- **Risk Management**: Add more sophisticated risk metrics and circuit breakers.
- **Documentation**: Clarify usage or add more examples.

Please refer to [CONTRIBUTING.md](CONTRIBUTING.md) for more detailed guidelines on our coding standards and development workflow.

---

## 📞 Contact

Project maintained by [Mmadrb](https://github.com/Mmadrb).

---

## 🏷️ Keywords & Tags

`#TradingBot` `#MachineLearning` `#CryptoTrading` `#QuantitativeFinance` `#AlgorithmicTrading` `#Python` `#CatBoost` `#Backtesting` `#OrderFlow` `#VolumeProfile` `#FinTech` `#DeepLearning` `#RiskManagement` `#BinanceAPI` `#CCXT` `#MLOps` `#XAI`
