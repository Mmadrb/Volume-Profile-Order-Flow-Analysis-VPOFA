# VPOFA6 V8.0.0

> **Next-generation institutional-grade AI Quant Trading Platform**
> Built on the production-proven V7 foundation. Engineered for hedge funds, proprietary trading firms, and quantitative research teams.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![V8 Status: Institutional](https://img.shields.io/badge/V8-Institutional-b8860b.svg)](#)

---

## What is V8?

V8 transforms the V7 production crypto-perpetual ML trading system into a **multi-asset, multi-strategy, multi-agent institutional AI quant platform** with state-of-the-art deep learning, reinforcement learning, an institutional risk engine, six-venue execution, and a complete MLOps pipeline.

**V8 by the numbers:**
- 43,000+ lines of code (165 Python modules + 65 deployment files)
- 28 major capability upgrades over V7
- 7 supported asset classes, 6 supported venues, 6 ML model families
- 8 specialized AI agents + RL-based adaptive trading policies
- 12 circuit breakers + VaR/ES/Monte Carlo/stress testing
- 16-service single-host Docker Compose deployment (installable in <1 hour)
- 4 comprehensive Word documents (~217KB, 100+ pages)

**100% backward compatible with V7** — all V7 modules preserved under `vpofa6/` and remain importable.

---

## Documentation (deliverables in `/download/`)

| Document | Audience | Purpose |
|----------|----------|---------|
| `VPOFA6_V8_Technical_Whitepaper.docx` | VC / Investor DD | Defensible moat, market opportunity, commercial readiness |
| `VPOFA6_V8_Architecture_Document.docx` | CTO / Architects | DDD layering, bounded contexts, CQRS, scalability |
| `VPOFA6_V8_Implementation_Roadmap.docx` | Engineering leadership | 4-quarter plan with epics, KPIs, risks, hiring |
| `VPOFA6_V8_API_Documentation.docx` | Developers | Python API reference for every module |

---

## V8 Architecture (DDD-Layered)

```
┌────────────────────────────────────────────────────────────────────┐
│                       MLOps / Observability                        │
│  (CI/CD, Docker, K8s, Prometheus, Grafana, Jaeger, Loki, MLflow)  │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│                     Application Layer (CQRS)                       │
│  Commands: PlaceOrder, CancelOrder, GenerateSignal, PromoteModel   │
│  Queries: GetPortfolio, GetRiskMetrics, GetDriftStatus             │
│  Services: UnitOfWork, EventBus, ApplicationService                │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ depends on
┌──────────────────────────────▼─────────────────────────────────────┐
│                        Domain Layer (pure)                         │
│  Entities: Order, Fill, Position, Portfolio, Signal, ModelArtifact │
│  Value Objects: Symbol, Price, Quantity, Money, CorrelationId      │
│  Events: OrderPlaced, SignalGenerated, ModelPromoted, DriftDetected│
│  Services: PricingService, PnlCalculator, RiskCalculator           │
│  Repository Ports: OrderRepository, ModelRepository, ...           │
└──────────────────────────────┬─────────────────────────────────────┘
                                ▲ implemented by
┌───────────────────────────────┴────────────────────────────────────┐
│                  Capability Modules (implement ports)              │
│ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│ │ Feature  │ │  Model   │ │   XAI    │ │  Drift   │ │Advanced  │  │
│ │  Store   │ │ Registry │ │SHAP+LIME │ │   Engine │ │   ML     │  │
│ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│ │ Multi-   │ │   RL     │ │   Risk   │ │Execution │ │ Order    │  │
│ │  Agent   │ │ PPO/SAC  │ │  Engine  │ │  Engine  │ │  Flow    │  │
│ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│                    Infrastructure Layer                            │
│  SQLite/Postgres Repos · Redis Cache · S3 Storage · Broker SDKs   │
└────────────────────────────────────────────────────────────────────┘
```

---

## Module Inventory

| Module | Path | Purpose | LOC |
|--------|------|---------|-----|
| Domain Layer | `vpofa6_v8/domain/` | Pure business logic, entities, value objects, events, services, repository ports | ~1,500 |
| Application Layer | `vpofa6_v8/application/` | CQRS command/query handlers, Unit of Work, Event Bus | ~1,000 |
| Infrastructure | `vpofa6_v8/infrastructure/` | SQLite + in-memory repositories, Redis cache, S3 storage | ~700 |
| Feature Store | `vpofa6_v8/feature_store/` | Offline/online stores, PIT joins, lineage, data versioning | ~5,000 |
| Model Registry | `vpofa6_v8/model_registry/` | SQLite registry, MLflow, bias audit, champion/challenger | ~1,400 |
| XAI | `vpofa6_v8/xai/` | SHAP + LIME + decision explainer | ~770 |
| Drift Detection | `vpofa6_v8/drift/` | PSI, KS, ADWIN, Page-Hinkley, DDM, EDDM, multiple testing correction | ~1,290 |
| Advanced ML Models | `vpofa6_v8/ml/models/` | PatchTST, TFT, N-BEATS, Informer, DeepLOB + factory | ~3,200 |
| Ensemble | `vpofa6_v8/ensemble/` | Stacking, blending, BMA, voting + weight optimizer | ~1,900 |
| Multi-Agent | `vpofa6_v8/agents/` | 8 specialized agents + orchestrator + message bus | ~2,500 |
| Reinforcement Learning | `vpofa6_v8/rl/` | Trading env, PPO/SAC/DDPG/TD3/A2C, online learner | ~1,060 |
| Risk Engine | `vpofa6_v8/risk/` | VaR, ES, MC, stress, BL, HRP, Kelly, 12 breakers | ~4,800 |
| Execution Engine | `vpofa6_v8/execution/` | 6 broker adapters + SOR + 5 algorithms + FIX 4.4 | ~4,200 |
| Order Flow | `vpofa6_v8/orderflow/` | Tick processor, L2 OB, footprint, CVD | ~2,000 |
| MLOps | `vpofa6_v8/mlops/` | CI/CD, Docker, K8s, monitoring, auto-retrain | ~5,500 |
| V7 (preserved) | `vpofa6/` | Original V7 modules — fully importable | ~11,300 |

---

## Quickstart

### 1. Verify V8 imports

```bash
cd vpofa6_v8
python -c "
from vpofa6_v8 import get_version
print('VPOFA6 V8 version:', get_version())

from vpofa6_v8.feature_store import FeatureStore
from vpofa6_v8.risk import RiskEngine
from vpofa6_v8.agents import AgentOrchestrator
from vpofa6_v8.execution import ExecutionEngine
from vpofa6_v8.model_registry import ModelRegistry
from vpofa6_v8.drift import DriftEngine
from vpofa6_v8.xai import ExplainerFactory
from vpofa6_v8.mlops import AutoRetrainer
from vpofa6_v8.ml.models.factory import ModelFactory
print('All V8 modules import OK')
print('Available ML models:', ModelFactory.list_available())
"
```

### 2. Deploy single-host Docker Compose

```bash
cd deploy/docker
cp .env.example .env
# Edit .env: set VPOFA6_MODE=paper, add API keys (trade-only, no withdrawal)
docker-compose up -d
# Wait for healthchecks (typically 60-90s)
docker-compose ps
```

Services exposed:
- API: http://localhost:8000
- MLflow: http://localhost:5000
- Grafana: http://localhost:3000 (admin/admin)
- Prometheus: http://localhost:9090
- Jaeger: http://localhost:16686

### 3. Read the documentation

Open the four `.docx` files in `/download/` with Microsoft Word, LibreOffice, or Google Docs.

---

## V7 → V8 Migration

V8 is **100% backward compatible** with V7. The V7 package (`vpofa6/`) is preserved unchanged. V8 modules live under `vpofa6_v8/`. Existing V7 code continues to work; new code can adopt V8 modules incrementally.

**Recommended migration order:**
1. **Q1**: Adopt the Feature Store (replace ad-hoc feature computation).
2. **Q1**: Adopt the Model Registry + Bias Audit (replace V7's `registry.json`).
3. **Q2**: Replace V7's CatBoost-only pipeline with the Model Factory + Ensemble.
4. **Q3**: Adopt the Risk Engine (replaces V7's `RiskGuard`).
5. **Q3**: Adopt the Execution Engine (replaces V7's `live/` subpackage).
6. **Q4**: Adopt the Multi-Agent orchestrator for decision-making.

---

## Safety Invariants (preserved from V7 + 2 new in V8)

1. Default mode is `research`/`paper`. Live requires explicit confirmation.
2. No real order may be sent without pre-trade risk checks.
3. All orders use idempotent client order IDs.
4. Reconciliation halts trading if internal ledger disagrees with exchange.
5. Kill switch (manual + automatic) is always available.
6. Stale data / stale model / volatility halts block new entries.
7. Model files are checksummed + signed; untrusted loads require explicit flag.
8. **V8 NEW**: No feature computation may use future data (point-in-time enforced by Feature Store).
9. **V8 NEW**: No model may be deployed without passing the bias audit.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Disclaimer

This software is provided for research and educational purposes only. Trading involves substantial risk of loss. Past performance does not guarantee future results. Never trade with money you cannot afford to lose.
