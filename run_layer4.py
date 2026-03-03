"""run_layer4.py – Train and predict using real NSE data (Layers 2→3→4)."""
import logging
from swing_scanner.config.settings import AppConfig
from swing_scanner.config.ml_settings import MLConfig
from swing_scanner.services.ingestion import IngestionPipeline
from swing_scanner.services.features import FeatureBuilder
from swing_scanner.services.ml import ModelTrainer, ModelPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

# ── Step 1: Ingest real NSE data (Layer 2) ─────────────────────────────────
app_cfg = AppConfig()
ingestion = IngestionPipeline(app_cfg)
ingestion_result = ingestion.run()
unified_df = ingestion_result.unified_df          # ← real market data

# ── Step 2: Build features (Layer 3) ──────────────────────────────────────
feature_result = FeatureBuilder(app_cfg).build(unified_df)
feature_df = feature_result.feature_df

print(f"\nFeature DataFrame shape: {feature_df.shape}")
print(f"Columns sample: {list(feature_df.columns[:6])}\n")

# ── Step 3: Train models (Layer 4) ────────────────────────────────────────
symbols = ["RELIANCE", "TCS", "INFY"]          # ← add any NSE symbols you want

cfg = MLConfig()
trainer = ModelTrainer(cfg)
results = trainer.train_all(feature_df, symbols=symbols)

for sym, res in results.items():
    print(f"[{sym}] accuracy={res.metrics.accuracy:.4f}  "
          f"roc_auc={res.metrics.roc_auc:.4f}  "
          f"top_features={list(res.feature_importance.top_n(3).keys())}")

# ── Step 4: Predict (Layer 4) ─────────────────────────────────────────────
predictor = ModelPredictor(cfg)
batch = predictor.predict_all(feature_df, symbols=symbols)

print("\n── Predictions ──────────────────────────────────────────")
for pred in batch.predictions:
    print(f"  {pred.symbol.upper():12s} → {pred.predicted_direction:7s}  "
          f"bull={pred.bullish_probability:.2%}  "
          f"bear={pred.bearish_probability:.2%}  "
          f"confidence={pred.confidence:.2%}")

print("\n── Top 3 Bullish ─────────────────────────────────────────")
for p in batch.top_bullish(3):
    print(f"  {p.symbol.upper():12s}  {p.bullish_probability:.2%}")

print("\n── Top 3 Bearish ─────────────────────────────────────────")
for p in batch.top_bearish(3):
    print(f"  {p.symbol.upper():12s}  {p.bearish_probability:.2%}")