"""
api/services/model_registry.py
================================
ModelRegistry — loads trained per-symbol models from disk.

Understands the nested versioned layout that ModelTrainer produces:
    models/reliance/20260302T051710Z.pkl
    models/reliance/20260302T051710Z.json
    models/reliance/latest.txt

Also supports legacy flat layout:
    models/metadata.json  +  models/RELIANCE.pkl
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ModelMeta:
    """Metadata for a single loaded model."""
    symbol:         str
    model_version:  str
    trained_at:     str
    feature_names:  List[str]
    threshold:      float = 0.55
    hold_days:      int   = 3
    model_type:     str   = "xgboost"


class ModelRegistry:
    """
    Loads per-symbol ML models. Auto-detects layout:

    Nested (ModelTrainer output):
        models/{symbol}/latest.txt  -> version string
        models/{symbol}/{version}.pkl
        models/{symbol}/{version}.json

    Flat (legacy):
        models/metadata.json
        models/RELIANCE.pkl
    """

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = Path(model_dir)
        self._models:    Dict[str, Any]       = {}
        self._meta:      Dict[str, ModelMeta] = {}
        self._loaded_at: Optional[datetime]   = None

    def load_all(self) -> None:
        if not self._model_dir.exists():
            logger.warning("Model directory not found: %s", self._model_dir)
            return

        # Detect layout
        has_nested = any(
            (d / "latest.txt").exists()
            for d in self._model_dir.iterdir()
            if d.is_dir()
        )
        if has_nested:
            self._load_nested()
        elif (self._model_dir / "metadata.json").exists():
            self._load_from_manifest(self._model_dir / "metadata.json")
        else:
            self._load_flat_scan()

        self._loaded_at = datetime.utcnow()
        logger.info("ModelRegistry: loaded %d model(s) — %s",
                    len(self._models), list(self._models.keys()))

    @property
    def loaded_symbols(self) -> List[str]:
        return list(self._models.keys())

    def list_symbols(self) -> List[str]:
        return self.loaded_symbols

    @property
    def is_loaded(self) -> bool:
        return bool(self._models)

    def _resolve(self, symbol: str) -> str:
        """Find the internal key for symbol, trying multiple formats."""
        for key in [symbol, symbol.upper(), symbol.lower(),
                    symbol.replace(".NS", ""), symbol.replace(".NS", "").lower()]:
            if key in self._models:
                return key
        return symbol

    def get_model(self, symbol: str) -> Optional[Any]:
        return self._models.get(self._resolve(symbol))

    def get_meta(self, symbol: str) -> Optional[ModelMeta]:
        return self._meta.get(self._resolve(symbol))

    def has_model(self, symbol: str) -> bool:
        return self._resolve(symbol) in self._models

    def _load_nested(self) -> None:
        """Load nested versioned layout (ModelTrainer output)."""
        for symbol_dir in sorted(self._model_dir.iterdir()):
            if not symbol_dir.is_dir():
                continue
            latest_file = symbol_dir / "latest.txt"
            if not latest_file.exists():
                continue
            symbol  = symbol_dir.name
            version = latest_file.read_text(encoding="utf-8").strip()
            pkl_path  = symbol_dir / f"{version}.pkl"
            json_path = symbol_dir / f"{version}.json"
            if not pkl_path.exists():
                logger.warning("Missing pkl for %s@%s", symbol, version)
                continue
            try:
                model = self._load_pkl(pkl_path)
                meta_dict: dict = {}
                if json_path.exists():
                    with open(json_path, encoding="utf-8") as f:
                        meta_dict = json.load(f)
                self._models[symbol] = model
                self._meta[symbol]   = ModelMeta(
                    symbol        = symbol,
                    model_version = meta_dict.get("version", version),
                    trained_at    = meta_dict.get("trained_at", ""),
                    feature_names = meta_dict.get("feature_names", []),
                    hold_days     = meta_dict.get("forward_days", 3),
                    model_type    = meta_dict.get("backend", "xgboost"),
                )
                logger.info("Loaded %s (v=%s, features=%d)",
                            symbol, version, len(self._meta[symbol].feature_names))
            except Exception as exc:
                logger.error("Failed to load %s: %s", symbol, exc)

    def _load_from_manifest(self, manifest_path: Path) -> None:
        with open(manifest_path) as f:
            raw = json.load(f)
        entries = raw if isinstance(raw, list) else raw.get("models", [])
        for entry in entries:
            symbol = entry.get("symbol", "")
            pkl = self._model_dir / f"{symbol}.pkl"
            if not pkl.exists():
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
                    model_type    = entry.get("model_type", "xgboost"),
                )
            except Exception as exc:
                logger.error("Failed to load %s: %s", symbol, exc)

    def _load_flat_scan(self) -> None:
        for pkl in sorted(self._model_dir.glob("*.pkl")):
            symbol = pkl.stem.upper()
            try:
                model = self._load_pkl(pkl)
                self._models[symbol] = model
                self._meta[symbol]   = ModelMeta(
                    symbol=symbol, model_version="unknown",
                    trained_at="", feature_names=[])
            except Exception as exc:
                logger.error("Failed to load %s: %s", pkl.name, exc)

    @staticmethod
    def _load_pkl(path: Path) -> Any:
        import joblib
        return joblib.load(path)