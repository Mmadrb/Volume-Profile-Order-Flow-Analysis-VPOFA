"""
VPOFA6 V8 — Central configuration registry.

This module owns V8-specific configuration. V7 configuration lives in
`vpofa6.config` and is preserved unchanged. V8 modules import from here;
legacy modules continue to import from `vpofa6.config`.

Design principles:
  1. All runtime config is env-driven via pydantic-settings (V7 pattern).
  2. Static, compile-time constants live here as frozen dataclasses.
  3. No downstream module may hardcode fees, horizons, or ATR multipliers.
  4. V8 introduces asset-class awareness (crypto / equity / fx / futures),
     each with its own cost model and trading calendar.
  5. DDD bounded contexts each have their own config section, but the
     Settings object is the single source of truth at runtime.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — V8 subdirs under the V7 root, kept separate so rollback is trivial.
# ─────────────────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent

# V8 data layout — all new artifacts go here, V7 dirs untouched.
V8_DATA_DIR = Path(os.environ.get("VPOFA6_V8_DATA_DIR", ROOT_DIR / "vpofa6_v8_data"))
V8_MODEL_DIR = Path(os.environ.get("VPOFA6_V8_MODEL_DIR", ROOT_DIR / "vpofa6_v8_models"))
V8_PLAN_DIR = Path(os.environ.get("VPOFA6_V8_PLAN_DIR", ROOT_DIR / "vpofa6_v8_plans"))

# Feature Store layout
FEATURE_STORE_OFFLINE_DIR = V8_DATA_DIR / "feature_store" / "offline"
FEATURE_STORE_ONLINE_DIR = V8_DATA_DIR / "feature_store" / "online"
FEATURE_STORE_REGISTRY_PATH = V8_DATA_DIR / "feature_store" / "registry.db"

# Data versioning — DVC-style content-addressable store
DATA_VERSION_STORE = V8_DATA_DIR / "versioned"
DATA_VERSION_REGISTRY = V8_DATA_DIR / "versioned" / "manifest.json"

# Model Registry — V8 models only (V7 registry.json preserved separately)
MODEL_REGISTRY_DB = V8_MODEL_DIR / "registry.db"
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{V8_MODEL_DIR / 'mlflow.db'}")
MLFLOW_ARTIFACT_ROOT = os.environ.get("MLFLOW_ARTIFACT_ROOT", str(V8_MODEL_DIR / "mlruns"))

# Drift detection artifacts
DRIFT_BASELINE_DIR = V8_DATA_DIR / "drift" / "baselines"
DRIFT_REPORTS_DIR = V8_DATA_DIR / "drift" / "reports"

# Order flow / L2 / tick data
TICK_DATA_DIR = V8_DATA_DIR / "ticks"
ORDERBOOK_DATA_DIR = V8_DATA_DIR / "orderbook"
FOOTPRINT_DATA_DIR = V8_DATA_DIR / "footprint"

# Observability
OBSERVABILITY_DIR = V8_DATA_DIR / "observability"
TRACES_DIR = OBSERVABILITY_DIR / "traces"
METRICS_DIR = OBSERVABILITY_DIR / "metrics"

# Ensure all dirs exist (idempotent — safe on every import)
for _d in (
    V8_DATA_DIR, V8_MODEL_DIR, V8_PLAN_DIR,
    FEATURE_STORE_OFFLINE_DIR, FEATURE_STORE_ONLINE_DIR,
    DATA_VERSION_STORE, DRIFT_BASELINE_DIR, DRIFT_REPORTS_DIR,
    TICK_DATA_DIR, ORDERBOOK_DATA_DIR, FOOTPRINT_DATA_DIR,
    OBSERVABILITY_DIR, TRACES_DIR, METRICS_DIR,
):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # import must never crash on permission issues


# ─────────────────────────────────────────────────────────────────────────────
# ASSET CLASS ENUM — V8 is multi-asset (V7 was crypto-perp only).
# ─────────────────────────────────────────────────────────────────────────────

class AssetClass(str, Enum):
    CRYPTO_PERP = "crypto_perp"
    CRYPTO_SPOT = "crypto_spot"
    EQUITY = "equity"
    ETF = "etf"
    FX = "fx"
    FUTURES = "futures"
    COMMODITY = "commodity"


# ─────────────────────────────────────────────────────────────────────────────
# ADVANCED MODEL CONFIG — V8's deep-learning model registry.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PatchTSTConfig:
    """PatchTST: A Time Series is Worth 64 Words (Nie et al., 2023)."""
    patch_len: int = 16          # patch length
    stride: int = 8              # patch stride
    d_model: int = 128           # transformer hidden dim
    n_heads: int = 4             # attention heads
    n_layers: int = 3            # transformer blocks
    dropout: float = 0.1
    forecast_horizon: int = 1    # bars ahead to predict
    lookback: int = 96           # input sequence length (bars)
    learning_rate: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 50
    early_stopping_patience: int = 8


@dataclass(frozen=True)
class TFTConfig:
    """Temporal Fusion Transformer (Lim et al., 2021)."""
    hidden_size: int = 64
    lstm_hidden: int = 64
    attention_heads: int = 4
    dropout: float = 0.1
    encoder_length: int = 96     # past context
    decoder_length: int = 24     # forecast horizon
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 50
    early_stopping_patience: int = 10
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class NBEATSConfig:
    """N-BEATS: Basis Expansion (Oreshkin et al., 2019)."""
    stack_types: tuple[str, ...] = ("trend", "seasonality")
    nb_blocks_per_stack: int = 3
    hidden_layer_units: int = 256
    n_layers_per_block: int = 4
    theta_dim: int = 32
    backcast_length: int = 96
    forecast_length: int = 1
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 100
    early_stopping_patience: int = 10


@dataclass(frozen=True)
class InformerConfig:
    """Informer: Efficient Transformers for Long Sequences (Zhou et al., 2021)."""
    d_model: int = 128
    n_heads: int = 8
    n_encoder_layers: int = 2
    n_decoder_layers: int = 1
    dropout: float = 0.05
    factor: int = 5              # ProbSparse sampling factor
    enc_in: int = 1
    dec_in: int = 1
    c_out: int = 1
    seq_len: int = 96
    label_len: int = 48
    pred_len: int = 1
    distil: bool = True
    learning_rate: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 50


@dataclass(frozen=True)
class DeepLOBConfig:
    """DeepLOB: Limit Order Book CNN+LSTM (Zhang et al., 2019)."""
    conv1_filters: int = 32
    conv2_filters: int = 32
    kernel_size: int = (1, 2)
    lstm_hidden: int = 64
    lstm_layers: int = 1
    depth: int = 10              # number of L2 price levels
    n_features: int = 40         # 4 features × 10 levels (bid/ask price/qty)
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 50


@dataclass(frozen=True)
class EnsembleConfig:
    """Ensemble learning config."""
    method: str = "stacking"     # stacking | blending | bma | voting
    base_models: tuple[str, ...] = ("catboost", "patchtst", "tft", "nbeats")
    meta_model: str = "ridge"    # ridge | lasso | elasticnet | catboost | xgboost
    cv_folds: int = 5
    use_probabilities: bool = True
    weights_method: str = "ic"   # ic | sharpe | brier | equal | shrinkage
    min_models_for_ensemble: int = 2


@dataclass(frozen=True)
class RLConfig:
    """Reinforcement learning config (PPO/SAC for trading policies)."""
    algorithm: str = "ppo"       # ppo | sac | ddpg | td3 | a2c
    policy: str = "MlpPolicy"    # MlpLstmPolicy for recurrent
    learning_rate: float = 3e-4
    n_steps: int = 2048          # rollout buffer size
    batch_size: int = 64
    n_epochs: int = 10           # PPO epochs per update
    gamma: float = 0.99          # discount factor
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01       # entropy bonus
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    total_timesteps: int = 1_000_000
    eval_freq: int = 10_000
    n_eval_episodes: int = 10
    reward_shaping: str = "differential_sharpe"  # differential_sharpe | pnl | sortino


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-AGENT CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AgentConfig:
    """Configuration for the multi-agent orchestrator."""
    max_concurrent_agents: int = 8
    message_timeout_seconds: int = 30
    agent_restart_policy: str = "exponential_backoff"  # at_most_once | exponential_backoff | always
    agent_max_restarts: int = 5
    orchestrator_strategy: str = "consensus"  # consensus | hierarchical | market | voting
    consensus_threshold: float = 0.6
    enable_agent_xai: bool = True   # every agent decision must be explainable
    audit_all_messages: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# RISK ENGINE CONFIG — V8 institutional grade
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RiskEngineConfig:
    """Institutional risk engine configuration."""
    # VaR
    var_confidence_levels: tuple[float, ...] = (0.95, 0.99)
    var_horizons_days: tuple[int, ...] = (1, 5, 10)
    var_method: str = "historical"  # historical | parametric | monte_carlo | cornish_fisher

    # Expected Shortfall (CVaR)
    es_confidence_levels: tuple[float, ...] = (0.95, 0.99)

    # Monte Carlo
    mc_simulations: int = 10_000
    mc_time_horizon_days: int = 1
    mc_random_seed: int = 42

    # Stress testing
    stress_scenarios: tuple[str, ...] = (
        "dotcom_2000", "gfc_2008", "flash_crash_2010",
        "covid_2020", "lutti_2021", "ftx_2022",
        "rate_hike_2022", "custom_portfolio_shock",
    )
    stress_shock_magnitude: float = 3.0  # std devs

    # Position sizing
    sizing_method: str = "kelly_fractional"  # kelly | kelly_fractional | vol_target | risk_parity | fixed
    kelly_fraction: float = 0.25  # quarter-Kelly for safety
    vol_target_annual: float = 0.15  # 15% annualized vol target
    max_position_size_pct: float = 0.30  # 30% of equity per position
    min_position_size_pct: float = 0.001

    # Portfolio optimization
    portfolio_optimizer: str = "black_litterman"  # markowitz | black_litterman | hrp | robust
    rebalance_frequency: str = "weekly"  # daily | weekly | monthly | signal_driven
    transaction_cost_bps: float = 5.0

    # Circuit breakers (inherited from V7 + new V8 ones)
    daily_loss_limit: float = 0.02
    weekly_loss_limit: float = 0.05
    trailing_30d_drawdown_limit: float = 0.10
    max_gross_exposure: float = 2.00
    max_net_bias: float = 0.80
    max_var_95: float = 0.03
    max_correlation: float = 0.70
    max_single_name_exposure: float = 0.30
    max_sector_exposure: float = 0.60


# ─────────────────────────────────────────────────────────────────────────────
# EXECUTION CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ExecutionConfig:
    """Low-latency execution engine config."""
    # Smart order routing
    sor_strategy: str = "best_price"  # best_price | twap | vwap | implementation_shortfall | pov
    twap_slices: int = 10
    vwap_participation_rate: float = 0.10
    min_slice_size_usd: float = 100.0
    slice_interval_seconds: float = 5.0

    # Latency targets (milliseconds)
    target_order_ack_latency_ms: float = 50.0
    target_market_data_latency_ms: float = 10.0
    max_acceptable_latency_ms: float = 500.0

    # Supported brokers / exchanges
    supported_venues: tuple[str, ...] = (
        "ibkr", "binance", "mt5", "alpaca", "oanda", "fix_generic",
    )

    # FIX protocol
    fix_config_path: str = "deploy/fix/fix_settings.yaml"
    fix_heartbeat_interval: int = 30
    fix_reset_seq_nums: bool = True

    # Order management
    order_timeout_seconds: int = 30
    max_retries: int = 3
    enable_iceberg: bool = True
    enable_dark_pools: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# MLOPS CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MLOpsConfig:
    """MLOps pipeline configuration."""
    # CI/CD
    ci_provider: str = "github_actions"  # github_actions | gitlab_ci | jenkins
    cd_strategy: str = "blue_green"  # blue_green | canary | rolling

    # Container
    container_registry: str = "ghcr.io/vpofa6"
    base_image: str = "python:3.11-slim"

    # Orchestration (single-host Docker Compose for V8 default)
    orchestrator: str = "docker_compose"  # docker_compose | kubernetes | nomad
    namespace: str = "vpofa6-v8"

    # Monitoring
    metrics_backend: str = "prometheus"
    metrics_port: int = 9090
    grafana_port: int = 3000
    tracing_backend: str = "jaeger"
    tracing_port: int = 16686
    log_aggregation: str = "loki"

    # Auto-retraining
    auto_retrain_enabled: bool = True
    retrain_trigger: str = "drift"  # drift | schedule | performance | manual
    retrain_schedule_cron: str = "0 2 * * 6"  # weekly Saturday 02:00 UTC
    min_retrain_interval_hours: int = 24
    max_model_age_days: int = 30
    min_drift_psi: float = 0.20

    # Model promotion gates
    min_oos_ic_for_promotion: float = 0.04
    min_oos_sharpe_for_promotion: float = 0.8
    max_drawdown_for_promotion: float = 0.15
    require_xai_report: bool = True
    require_bias_audit: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# DRIFT DETECTION CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DriftConfig:
    """Drift detection configuration."""
    # Data drift
    data_drift_methods: tuple[str, ...] = ("psi", "ks", "chi2", "wd")
    psi_threshold: float = 0.20
    ks_p_value_threshold: float = 0.05
    wd_threshold: float = 0.10
    chi2_p_value_threshold: float = 0.05

    # Concept drift
    concept_drift_methods: tuple[str, ...] = ("adwin", "page_hinkley", "ddm", "eddm")
    adwin_delta: float = 0.002
    page_hinkley_threshold: float = 50.0
    page_hinkley_lambda: float = 50.0
    ddm_warning_level: float = 2.0
    ddm_drift_level: float = 3.0

    # Performance drift
    ic_decay_threshold: float = 0.50  # rolling IC drops to <50% of train IC
    sharpe_decay_threshold: float = 0.50
    min_bars_before_judgment: int = 100

    # Multiple testing correction
    correction_method: str = "bonferroni"  # bonferroni | bh | holm | by

    # Baseline refresh
    baseline_refresh_days: int = 30
    min_baseline_size: int = 1000


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE STORE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureStoreConfig:
    """Feature Store configuration."""
    # Offline store (training) — parquet on disk, S3-compatible
    offline_backend: str = "parquet"  # parquet | delta | iceberg | s3
    offline_path: str = str(FEATURE_STORE_OFFLINE_DIR)

    # Online store (serving) — Redis for sub-ms latency
    online_backend: str = "redis"  # redis | dynamodb | cassandra | sqlite
    online_path: str = str(FEATURE_STORE_ONLINE_DIR)
    online_ttl_seconds: int = 86400  # 24h

    # Point-in-time correctness
    pit_join_tolerance_seconds: int = 0  # exact join by default
    pit_event_time_column: str = "event_ts"
    pit_as_of_column: str = "as_of"

    # Materialization
    materialization_interval_minutes: int = 60
    materialization_lookback_bars: int = 100

    # Feature validation
    validate_feature_schema: bool = True
    fail_on_missing_features: bool = True
    fail_on_type_mismatch: bool = True

    # Lineage
    enable_lineage_tracking: bool = True
    lineage_backend: str = "sqlite"  # sqlite | postgres | neo4j


# ─────────────────────────────────────────────────────────────────────────────
# XAI CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class XAIConfig:
    """Explainable AI configuration."""
    # SHAP
    shap_method: str = "tree"  # tree | kernel | deep | gradient
    shap_background_samples: int = 100
    shap_max_evals: int = 2000

    # LIME
    lime_num_features: int = 10
    lime_num_samples: int = 5000

    # Explainability scope
    explain_global: bool = True   # feature importance on training data
    explain_local: bool = True    # per-prediction explanations
    explain_decisions: bool = True  # explain trade decisions

    # Caching
    cache_explanations: bool = True
    cache_ttl_hours: int = 24


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON INSTANCES
# ─────────────────────────────────────────────────────────────────────────────

PATCHTST = PatchTSTConfig()
TFT = TFTConfig()
NBEATS = NBEATSConfig()
INFORMER = InformerConfig()
DEEPLOB = DeepLOBConfig()
ENSEMBLE = EnsembleConfig()
RL = RLConfig()
AGENT = AgentConfig()
RISK_ENGINE = RiskEngineConfig()
EXECUTION = ExecutionConfig()
MLOPS = MLOpsConfig()
DRIFT = DriftConfig()
FEATURE_STORE = FeatureStoreConfig()
XAI = XAIConfig()
