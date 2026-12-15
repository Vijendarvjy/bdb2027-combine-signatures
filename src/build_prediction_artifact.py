"""Fit and package the Render-ready first-season snap models."""

from __future__ import annotations

import joblib
import sklearn

from .prediction_app import MODEL_ARTIFACT, train_models


def main() -> None:
    models, schema = train_models()
    bundle = {
        "scikit_learn_version": sklearn.__version__,
        "models": models,
        "schema": schema,
    }
    MODEL_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_ARTIFACT, compress=3)
    print(f"Saved position models to {MODEL_ARTIFACT}")
    print(f"Artifact size: {MODEL_ARTIFACT.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
