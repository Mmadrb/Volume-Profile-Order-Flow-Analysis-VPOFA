"""ML Engine: market regime detection (VPOFA v4.5).

The only output is a RegimeContext. The ML Engine never sets entry, stop,
target or size, reads no account state and places no orders.

Contract: DATA_API_CONTRACTS.md section 4.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from engine_contracts import (
    DEFAULT_RULE_MODEL, FEATURE_SET_VERSION, SCHEMA_VERSION, RegimeContext,
    build_regime_context, file_sha256, iso_utc, json_safe, parse_utc,
    uncertain_regime_context,
)
from regime_engine import (
    HMMRegimeDetector, REGIMES, LightGBMRegimeDetector, RuleRegimeDetector,
    build_regime_features, result_from_probs,
)

log = logging.getLogger("vpofa.ml_engine")

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = PROJECT_DIR / "vpofa_models" / "regime"


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────

def save_regime_model(
    detector: Any,
    *,
    model_id: str,
    model_type: str,
    version: str,
    trained_until: Optional[str],
    feature_set_version: str = FEATURE_SET_VERSION,
    data_version: str = "",
    metrics: Optional[dict[str, Any]] = None,
    models_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Save a fitted regime detector with a SHA-256 sidecar. Returns metadata."""
    import joblib

    d = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    d.mkdir(parents=True, exist_ok=True)
    artifact = d / f"{model_id}.joblib"
    joblib.dump(detector, artifact)
    sha = file_sha256(artifact)
    meta = {
        "model_id": model_id,
        "model_type": model_type,
        "model_version": str(version),
        "artifact_path": str(artifact),
        "artifact_sha256": sha,
        "trained_until": trained_until,
        "feature_set_version": feature_set_version,
        "data_version": data_version,
        "saved_at": iso_utc(pd.Timestamp.now(tz="UTC")),
        "metrics": json_safe(metrics or {}),
    }
    (d / f"{model_id}.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def load_regime_model(meta: dict[str, Any], models_dir: Optional[str | Path] = None) -> Any:
    """Load a regime detector and check its SHA-256 sidecar."""
    import joblib

    model_id = str(meta.get("model_id") or "")
    path_raw = meta.get("artifact_path")
    if path_raw:
        path = Path(path_raw)
    else:
        d = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        path = d / f"{model_id}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Regime model file not found: {path}")
    expected = str(meta.get("artifact_sha256") or "")
    if expected:
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(
                f"Regime model checksum mismatch for {model_id}: expected {expected[:12]}, got {actual[:12]}."
            )
    return joblib.load(path)


def meta_from_model_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": row.get("model_id"),
        "model_type": row.get("model_type") or "lightgbm",
        "model_version": row.get("version") or row.get("model_version") or "1.0",
        "artifact_path": row.get("artifact_path") or "",
        "artifact_sha256": row.get("artifact_sha256") or "",
        "trained_until": row.get("trained_until"),
        "feature_set_version": row.get("feature_set_version") or FEATURE_SET_VERSION,
        "data_version": row.get("data_version") or "",
    }


def load_model(row: Optional[dict[str, Any]]) -> tuple[Optional[Any], dict[str, Any]]:
    """Load one model_registry row as (detector, meta). None -> rule baseline.

    Used for the champion and for the Shadow Mode challenger. When the artifact
    is missing or fails its checksum, returns (None, meta with 'error'), so
    detection fails closed (UNCERTAIN).
    """
    if not row:
        return RuleRegimeDetector(), dict(DEFAULT_RULE_MODEL)
    meta = meta_from_model_row(row)
    if meta["model_type"] == "rule":
        return RuleRegimeDetector(), meta
    try:
        return load_regime_model(meta), meta
    except Exception as exc:
        log.error("Model load failed for %s: %s", meta.get("model_id"), exc)
        meta = dict(meta)
        meta["error"] = str(exc)
        return None, meta


def load_champion() -> tuple[Optional[Any], dict[str, Any]]:
    """Return (detector, meta) for the champion model, or the rule baseline.

    When the champion artifact is missing or fails its checksum, returns
    (None, meta with 'error'), so detection fails closed (UNCERTAIN).
    """
    row = None
    try:
        import storage
        storage.init_db()
        row = storage.get_champion_model()
    except Exception as exc:  # no usable registry -> rule baseline
        log.warning("Champion lookup failed, using rule baseline: %s", exc)
    if not row:
        meta = dict(DEFAULT_RULE_MODEL)
        return RuleRegimeDetector(), meta
    meta = meta_from_model_row(row)
    if meta["model_type"] == "rule":
        return RuleRegimeDetector(), meta
    try:
        detector = load_regime_model(meta)
        return detector, meta
    except Exception as exc:
        log.error("Champion model load failed: %s", exc)
        meta = dict(meta)
        meta["error"] = str(exc)
        return None, meta


def detector_factory(model_type: str, min_confidence: Optional[float] = None) -> Any:
    if model_type == "rule":
        return RuleRegimeDetector(min_confidence=0.45 if min_confidence is None else min_confidence)
    if model_type == "lightgbm":
        return LightGBMRegimeDetector(min_confidence=0.45 if min_confidence is None else min_confidence)
    if model_type == "hmm":
        return HMMRegimeDetector(min_confidence=0.45 if min_confidence is None else min_confidence)
    raise ValueError(f"Unknown regime model type: {model_type!r}")


# ─────────────────────────────────────────────────────────────────────────────
# DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _last_regime_from_storage(symbol: str, timeframe: str) -> Optional[str]:
    try:
        import storage
        from engine_contracts import stream_of
        row = storage.latest_regime_snapshot(stream_of(symbol, timeframe))
        return str(row.get("regime")) if row and row.get("regime") else None
    except Exception:
        return None


def detect_regime(
    snapshot: Any,
    detector: Optional[Any] = None,
    model_meta: Optional[dict[str, Any]] = None,
    *,
    previous_regime: Optional[str] = None,
    min_confidence: float = 0.45,
    vp_window: int = 200,
    vp_bins: int = 80,
    include_vp: bool = True,
    now: Optional[pd.Timestamp] = None,
) -> RegimeContext:
    """Run the ML Engine on one MarketSnapshot. Returns a RegimeContext.

    Fail-closed: invalid data, a missing or corrupt model, or a detection
    error gives an UNCERTAIN context with the reason. This function never
    raises for those cases and never returns a direction or a size.
    """
    snap = snapshot
    if snap is None or not getattr(snap, "ok", False):
        reasons = ["Market data is not valid"]
        if snap is not None and getattr(snap, "errors", None):
            reasons.extend(list(snap.errors)[:5])
        elif snap is None:
            reasons = ["No market snapshot"]
        return uncertain_regime_context(
            snap, reasons, symbol=getattr(snap, "symbol", ""),
            timeframe=getattr(snap, "timeframe", ""), now=now,
            model_meta=model_meta, min_confidence=min_confidence,
        )

    meta: dict[str, Any] = {}
    if detector is None:
        if model_meta is None:
            detector, meta = load_champion()
        else:
            meta = dict(DEFAULT_RULE_MODEL)
            meta.update(model_meta)
            mtype = str(meta.get("model_type") or "rule")
            if meta.get("error"):
                return uncertain_regime_context(
                    snap, [f"Regime model unavailable: {meta['error']}"],
                    model_meta=meta, min_confidence=min_confidence, now=now,
                )
            if mtype == "rule":
                detector = RuleRegimeDetector(min_confidence=min_confidence)
            else:
                try:
                    detector = load_regime_model(meta)
                except Exception as exc:
                    return uncertain_regime_context(
                        snap, [f"Regime model unavailable: {exc}"],
                        model_meta=meta, min_confidence=min_confidence, now=now,
                    )
    else:
        meta = dict(DEFAULT_RULE_MODEL) if model_meta is None else dict(model_meta)
        if model_meta is None:
            mtype = str(getattr(detector, "name", "rule") or "rule")
            meta["model_type"] = mtype
            meta["model_id"] = f"regime-{mtype}-custom"
    if not meta:
        meta = dict(DEFAULT_RULE_MODEL)

    # Production confidence threshold (does not change the model).
    try:
        if hasattr(detector, "min_confidence"):
            detector.min_confidence = float(min_confidence)
    except Exception:
        pass

    try:
        features = build_regime_features(
            snap.bars, vp_window=int(vp_window), vp_bins=int(vp_bins), include_vp=bool(include_vp)
        )
        if features is None or len(features) == 0:
            raise ValueError("No regime features could be built")
        row = features.iloc[-1]
        if row.reindex(features.columns).isna().all():
            raise ValueError("All regime features are missing on the last bar")
        prev = previous_regime
        if prev is None:
            prev = _last_regime_from_storage(snap.symbol, snap.timeframe)
        mtype = str(meta.get("model_type") or getattr(detector, "name", "rule"))
        if mtype == "hmm" or isinstance(detector, HMMRegimeDetector):
            out = detector.predict_series(features)
            last = out.iloc[-1]
            probs = {}
            for r in REGIMES:
                col = f"prob_{r}"
                probs[r] = float(last[col]) if col in out.columns else 0.0
            res = result_from_probs(probs, float(min_confidence),
                                    ["HMM forward-filtered probabilities"], prev)
        else:
            res = detector.predict_row(row, prev)
        # Apply the production confidence threshold to every model type. The
        # detector's own threshold is not trusted here: min_confidence is config.
        probs = {r: float((res.probabilities or {}).get(r, 0.0)) for r in REGIMES}
        res = result_from_probs(probs, float(min_confidence),
                                list(getattr(res, "reasons", []) or []), prev)
        reasons = list(getattr(res, "reasons", []) or [])
        return build_regime_context(
            symbol=snap.symbol, timeframe=snap.timeframe, as_of=snap.as_of,
            bar_seconds=snap.bar_seconds, regime=str(res.regime),
            probabilities=dict(res.probabilities), confidence=float(res.confidence),
            uncertain=bool(res.uncertain), reasons=reasons,
            previous_regime=getattr(res, "previous_regime", prev),
            transition=bool(getattr(res, "transition", False)),
            model_meta=meta, snapshot_id=snap.snapshot_id, data_version=snap.data_version,
        )
    except Exception as exc:
        log.exception("Regime detection failed")
        return uncertain_regime_context(
            snap, [f"Regime detection failed: {exc}"], model_meta=meta,
            min_confidence=min_confidence, now=now,
        )
