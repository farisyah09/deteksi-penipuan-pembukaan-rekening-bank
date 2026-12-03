"""Model loading, feature cleaning, and inference service for Case A."""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn  # noqa: F401 - required for unpickling sklearn pipeline

MISSING_NEG1 = (
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
)


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same missing-value normalization used during training in kasus_A_fraud_baf.ipynb."""
    cleaned = df.copy()
    for col in MISSING_NEG1:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned[col] = cleaned[col].where(cleaned[col] != -1, np.nan)
    if "intended_balcon_amount" in cleaned.columns:
        cleaned["intended_balcon_amount"] = pd.to_numeric(
            cleaned["intended_balcon_amount"], errors="coerce"
        )
        cleaned["intended_balcon_amount"] = cleaned["intended_balcon_amount"].where(
            cleaned["intended_balcon_amount"] >= 0, np.nan
        )
    return cleaned


class FraudModelService:
    """Loads the exported joblib model and metadata and serves predictions."""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path,
        model_name: str = "fraud-hgb",
        model_version_override: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.meta_path = meta_path
        self.model_name = model_name
        self.model_version_override = model_version_override
        self.model: Any = None
        self.features: list[str] = []
        self.threshold: float = 0.5
        self.model_version: str = ""

    def load(self) -> None:
        """Load joblib pipeline and JSON metadata from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.meta_path}")

        self.model = joblib.load(self.model_path)
        with self.meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        self.features = list(meta["features"])
        self.threshold = float(meta["threshold"])

        if self.model_version_override:
            self.model_version = self.model_version_override
        else:
            digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
            self.model_version = digest[:12]

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score a single application dictionary and return Case A response fields."""
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded")

        row = {feat: payload.get(feat, np.nan) for feat in self.features}
        df = pd.DataFrame([row], columns=self.features)
        df = clean_features(df)

        fraud_score = float(self.model.predict_proba(df)[:, 1][0])
        is_fraud = bool(fraud_score >= self.threshold)

        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "fraud_score": fraud_score,
            "is_fraud": is_fraud,
            "threshold": self.threshold,
        }
