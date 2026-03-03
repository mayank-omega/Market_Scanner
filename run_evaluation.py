"""run_evaluation.py — Integration test with real NSE data."""
import logging
from datetime import date, timedelta
from swing_scanner.config.evaluation_config import EvaluationConfig
from swing_scanner.core.evaluation_models import PredictionRecord
from swing_scanner.services.evaluation import EvaluationService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

svc = EvaluationService(EvaluationConfig())

# Store 3 backdated predictions that are already due for evaluation
old_date = date.today() - timedelta(days=10)
records = [
    PredictionRecord(
        id=None, prediction_date=old_date, symbol="RELIANCE",
        predicted_direction="BULLISH", bullish_probability=0.72,
        bearish_probability=0.28, confidence_level="High",
        confidence_score=0.72, risk_score=3,
        model_version="test_v1", horizon_days=3,
    ),
    PredictionRecord(
        id=None, prediction_date=old_date, symbol="TCS",
        predicted_direction="BEARISH", bullish_probability=0.35,
        bearish_probability=0.65, confidence_level="Medium",
        confidence_score=0.65, risk_score=5,
        model_version="test_v1", horizon_days=3,
    ),
    PredictionRecord(
        id=None, prediction_date=old_date, symbol="INFY",
        predicted_direction="BULLISH", bullish_probability=0.68,
        bearish_probability=0.32, confidence_level="High",
        confidence_score=0.68, risk_score=4,
        model_version="test_v1", horizon_days=3,
    ),
]

stored = svc.store_predictions(records)
print(f"\nStored {len(stored)} predictions")

# Run evaluation — fetches real prices from yfinance
summary = svc.run_evaluation()
print(f"\nEvaluated: {summary.evaluated_count}  Skipped: {summary.skipped_count}")

# Print outcomes
outcomes = svc.get_outcomes()
print(f"\n{'Symbol':<12} {'Predicted':<10} {'Actual':<10} {'Entry':>8} {'Exit':>8} {'Chg%':>7} Result")
print("-" * 65)
for o in outcomes:
    result = "✓" if o.is_correct else "✗"
    print(f"{o.symbol:<12} {o.predicted_direction:<10} {o.actual_direction:<10} "
          f"{o.price_at_prediction:>8.2f} {o.price_at_evaluation:>8.2f} "
          f"{o.price_change_pct:>7.2f}% {result}")

# Print metrics
print("\n── Rolling 30-day Metrics ──")
for m in svc.get_rolling_metrics(window_days=30):
    sym = m.symbol or "ALL"
    print(f"{sym:<12}  acc={m.accuracy:.2%}  "
          f"prec={m.precision_score or 'N/A'}  "
          f"high_conf_acc={m.high_conf_accuracy or 'N/A'}")