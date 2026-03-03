"""
api/services/model_registry.py
================================
ModelRegistry — loads trained per-symbol models from disk and
serves them to the prediction service.

Design:
  - Models are saved by the ML training layer as  {symbol}.pkl  (joblib)
    inside  model_dir/  alongside a  metadata.json  manifest.
  - Registry loads all available models at startup.
  - Thread-safe read access (no writes after startup).
  - Falls back gracefully when a symbol model is missing.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_MANIFEST_FILE = "metadata.json"


@dataclass
class ModelMeta:
    """Metadata for a single loaded model."""
    symbol:         str
    model_version:  str
    trained_at:     str
    feature_names:  List[str]
    threshold:      float = 0.55
    hold_days:      int   = 3
    model_type:     str   = "lightgbm"


class ModelRegistry:
    """
    Loads and serves trained per-symbol ML models.

    Parameters
    ----------
    model_dir : Path
        Directory produced by the training layer.
        Expected layout::

            model_dir/
                metadata.json          ← manifest (list of ModelMeta dicts)
                RELIANCE.pkl           ← joblib-serialised pipeline/model
                TCS.pkl
                ...
    """

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = Path(model_dir)
        self._models:   Dict[str, Any]       = {}
        self._meta:     Dict[str, ModelMeta] = {}
        self._loaded_at: Optional[datetime]  = None

    # ── Public API ────────────────────────────────────────────────────────

    def load_all(self) -> None:
        """Load all models listed in metadata.json."""
        if not self._model_dir.exists():
            logger.warning(
                "Model directory does not exist: %s — running without models",
                self._model_dir,
            )
            return

        manifest_path = self._model_dir / _MANIFEST_FILE
        if not manifest_path.exists():
            logger.warning(
                "No metadata.json found in %s — scanning for .pkl files",
                self._model_dir,
            )
            self._load_from_disk_scan()
        else:
            self._load_from_manifest(manifest_path)

        self._loaded_at = datetime.utcnow()
        logger.info(
            "ModelRegistry: loaded %d model(s) from %s",
            len(self._models),
            self._model_dir,
        )

    @property
    def loaded_symbols(self) -> List[str]:
        return list(self._models.keys())

    @property
    def is_loaded(self) -> bool:
        return bool(self._models)

    def get_model(self, symbol: str) -> Optional[Any]:
        """Return the trained model object for *symbol*, or None."""
        return self._models.get(symbol)

    def get_meta(self, symbol: str) -> Optional[ModelMeta]:
        """Return metadata for *symbol*, or None."""
        return self._meta.get(symbol)

    def has_model(self, symbol: str) -> bool:
        return symbol in self._models

    # ── Private helpers ───────────────────────────────────────────────────

    def _load_from_manifest(self, manifest_path: Path) -> None:
        with open(manifest_path) as f:
            raw = json.load(f)

        entries = raw if isinstance(raw, list) else raw.get("models", [])
        for entry in entries:
            symbol = entry.get("symbol", "")
            pkl    = self._model_dir / f"{symbol}.pkl"
            if not pkl.exists():
                logger.warning("Model file missing for %s, skipping", symbol)
                continue
            try:
                model = self._load_pkl(pkl)
                self._models[symbol] = model
                self._meta[symbol]   = ModelMeta(
                    symbol        = symbol,
                    model_version = entry.get("model_version", "unknown"),
                    trained_at    = entry.get("trained_at", ""),
                    feature_names = entry.get("feature_names", []),
                    threshold     = entry.get("threshold", 0.55),
                    hold_days     = entry.get("hold_days", 3),
                    model_type    = entry.get("model_type", "lightgbm"),
                )
                logger.debug("Loaded model for %s (version=%s)", symbol, self._meta[symbol].model_version)
            except Exception as exc:
                logger.error("Failed to load model for %s: %s", symbol, exc)

    def _load_from_disk_scan(self) -> None:
        """Fallback: load any .pkl files found in model_dir."""
        for pkl in sorted(self._model_dir.glob("*.pkl")):
            symbol = pkl.stem.upper()
            try:
                model = self._load_pkl(pkl)
                self._models[symbol] = model
                self._meta[symbol]   = ModelMeta(
                    symbol        = symbol,
                    model_version = "unknown",
                    trained_at    = "",
                    feature_names = [],
                )
                logger.debug("Loaded model for %s (no manifest)", symbol)
            except Exception as exc:
                logger.error("Failed to load %s: %s", pkl.name, exc)

    @staticmethod
    def _load_pkl(path: Path) -> Any:
        import joblib
        return joblib.load(path)
