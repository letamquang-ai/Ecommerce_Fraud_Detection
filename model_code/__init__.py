"""Feature engineering and model development package for payment fraud detection.

Modules:
    config     Constants, forbidden-column guards, split ratios, paths.
    split      Chronological Train / Validation / Test split (zero leakage).
    history    Strictly causal customer/device history features (batch + online).
    features   Reusable scikit-learn FraudFeatureTransformer and preprocessors.
    select     Multi-stage leakage-free feature selection and ablation study.
    train      Hyperparameter tuning, imbalance baseline comparison, final fits.
    inference  Real-time single-transaction scoring API helper.
    report     Comparison charts and written model comparison summary.
"""

from .features import FraudFeatureTransformer, build_preprocessor
from .history import OnlineFeatureStore, compute_historical_features
from .inference import FraudModelScorer, score_single_transaction

__all__ = [
    "FraudFeatureTransformer",
    "build_preprocessor",
    "OnlineFeatureStore",
    "compute_historical_features",
    "FraudModelScorer",
    "score_single_transaction",
]
