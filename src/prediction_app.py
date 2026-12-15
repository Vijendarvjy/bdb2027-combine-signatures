"""Small local web app for first-season NFL snap predictions."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from wsgiref.util import setup_testing_defaults

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

try:
    from . import config
except ImportError:  # Running directly with `python src/prediction_app.py`.
    import config


WEB_DIR = Path(__file__).resolve().parents[1] / "web"
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_ARTIFACT = PROJECT_DIR / "models" / "first_season_snap_models.joblib"
TARGET = config.FIRST_SEASON_SNAP_TARGET_COLUMN
FEATURES = [
    "combine_height", "combine_weight", "forty", "bench_reps", "vertical",
    "broad_jump", "three_cone", "short_shuttle", "age_at_combine", "draft_year",
    "combine_position", "nfl_position", "college", "college_conference",
    "draft_round", "draft_overall_pick", "drafted", "draft_team",
    "prior_team_position_snap_volume", "prior_team_position_top1_share",
    "prior_team_position_top3_share", "prior_team_position_incumbents_100_snaps",
]
POSITION_MODEL = {
    "DB": "random_forest_absolute_error",
    "DL": "random_forest_absolute_error",
    "OL": "random_forest_absolute_error",
    "TE": "extra_trees_reference",
    "WR": "random_forest_absolute_error",
}
LABELS = {
    "combine_height": "Height (inches)", "combine_weight": "Weight (lb)",
    "forty": "40-yard dash (seconds)", "bench_reps": "Bench press reps",
    "vertical": "Vertical jump (inches)", "broad_jump": "Broad jump (inches)",
    "three_cone": "3-cone drill (seconds)", "short_shuttle": "20-yard shuttle (seconds)",
    "age_at_combine": "Age at combine", "draft_year": "Draft year",
    "combine_position": "Combine position", "nfl_position": "NFL position",
    "college": "College", "college_conference": "College conference",
    "draft_round": "Draft round", "draft_overall_pick": "Overall pick",
    "drafted": "Drafted", "draft_team": "Draft team",
    "prior_team_position_snap_volume": "Prior team snaps at position",
    "prior_team_position_top1_share": "Top incumbent snap share",
    "prior_team_position_top3_share": "Top 3 incumbents snap share",
    "prior_team_position_incumbents_100_snaps": "Incumbents with 100+ snaps",
}


def build_pipeline(frame: pd.DataFrame, estimator) -> Pipeline:
    numeric = [c for c in FEATURES if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in FEATURES if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers, remainder="drop")),
        ("regression", estimator),
    ])


def train_models() -> tuple[dict, dict]:
    path = config.PROCESSED_DIR / config.PROCESSED_DATA_FILES["historical_first_season_modeling_table"]
    frame = pd.read_parquet(path).dropna(subset=[TARGET]).copy()
    frame = frame.loc[frame.combine_position.isin(POSITION_MODEL)]
    models, schema = {}, {"positions": {}, "features": {}}
    for position, algorithm in POSITION_MODEL.items():
        selected_model = f"post_draft_{algorithm}"
        train = frame.loc[frame.combine_position.eq(position)].copy()
        cols = [c for c in FEATURES if train[c].notna().any()]
        X, y = train[cols], train[TARGET]
        if algorithm == "random_forest_absolute_error":
            estimator = RandomForestRegressor(criterion="absolute_error", n_estimators=120,
                                               random_state=42, n_jobs=-1)
            grid = {"regression__max_depth": [None],
                    "regression__min_samples_leaf": [5, 15],
                    "regression__max_features": [0.5]}
        else:
            estimator = ExtraTreesRegressor(random_state=42, n_jobs=-1)
            grid = {"regression__n_estimators": [100],
                    "regression__max_depth": [None, 8],
                    "regression__min_samples_leaf": [5],
                    "regression__max_features": [0.5]}
        cv = GroupKFold(n_splits=3)
        search = GridSearchCV(build_pipeline(train, estimator), grid,
                              scoring="neg_mean_absolute_error", cv=cv, n_jobs=1)
        search.fit(X, y, groups=train.draft_year)
        models[position] = (search.best_estimator_, cols)
        pipe = search.best_estimator_
        importance = pipe.named_steps["regression"].feature_importances_
        names = pipe.named_steps["preprocess"].get_feature_names_out()
        scores = {feature: 0.0 for feature in cols}
        feature_prefixes = sorted(cols, key=len, reverse=True)
        for name, score in zip(names, importance):
            source = name.split("__", 1)[-1]
            for feature in feature_prefixes:
                if source == feature or source.startswith(feature + "_"):
                    scores[feature] += float(score)
                    break
        ranked = sorted(cols, key=lambda c: scores[c], reverse=True)
        values = {}
        for feature in cols:
            series = train[feature].dropna()
            if pd.api.types.is_numeric_dtype(train[feature]):
                default = float(series.median()) if not series.empty else 0
                values[feature] = {"type": "number", "default": default,
                                   "min": float(series.quantile(.01)) if not series.empty else None,
                                   "max": float(series.quantile(.99)) if not series.empty else None,
                                   "step": 1 if feature in {"combine_height", "bench_reps", "draft_year", "draft_round", "draft_overall_pick", "drafted", "prior_team_position_incumbents_100_snaps"} else .1}
            else:
                modes = series.astype(str).value_counts().head(80).index.tolist()
                default = str(series.mode().iloc[0]) if not series.mode().empty else "Unknown"
                values[feature] = {"type": "select", "default": default,
                                   "options": modes}
        schema["positions"][position] = {
            "model": algorithm.replace("_", " "),
            "mae": float(pd.read_csv(config.TABLES_DIR / "historical_first_season_count_tuning_development_summary.csv")
                          .query("combine_position == @position and model == @selected_model")
                          .mean_mae.iloc[0]) if (config.TABLES_DIR / "historical_first_season_count_tuning_development_summary.csv").exists()
                       else None,
            "ranked_features": [{"key": c, "label": LABELS.get(c, c),
                                 "importance": scores[c], "default": values[c]} for c in ranked],
            "defaults": {c: values[c]["default"] for c in cols},
            "model_id": position,
        }
    return models, schema


def load_model_bundle() -> tuple[dict, dict]:
    """Load packaged models, with local training as a development fallback."""
    if not MODEL_ARTIFACT.exists():
        return train_models()
    bundle = joblib.load(MODEL_ARTIFACT)
    expected_version = bundle.get("scikit_learn_version")
    if expected_version != sklearn.__version__:
        raise RuntimeError(
            f"Model artifact uses scikit-learn {expected_version}, but this runtime has "
            f"{sklearn.__version__}. Install the version pinned in requirements.txt."
        )
    return bundle["models"], bundle["schema"]


_models_cache: tuple[dict, dict] | None = None
_models_lock = threading.Lock()


def get_model_bundle() -> tuple[dict, dict]:
    global _models_cache
    if _models_cache is None:
        with _models_lock:
            if _models_cache is None:
                _models_cache = load_model_bundle()
    return _models_cache


def predict(payload: dict, models: dict, schema: dict) -> dict:
    position = payload.get("combine_position")
    if position not in models:
        raise ValueError("Choose a supported combine position.")
    estimator, columns = models[position]
    defaults = schema["positions"][position]["defaults"]
    row = {column: payload.get(column, defaults[column]) for column in columns}
    for column in columns:
        value = row[column]
        if isinstance(value, (int, float)) and not np.isfinite(value):
            raise ValueError(f"{LABELS.get(column, column)} must be a finite number.")
    prediction = max(0.0, float(estimator.predict(pd.DataFrame([row], columns=columns))[0]))
    return {
        "prediction": round(prediction),
        "position": position,
        "model": schema["positions"][position]["model"],
        "mae": schema["positions"][position]["mae"],
    }


class Handler(BaseHTTPRequestHandler):
    models: dict = {}
    schema: dict = {}

    def send_json(self, value, status=200):
        payload = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route = urlparse(self.path).path
        if route == "/api/schema":
            return self.send_json(self.schema)
        file = WEB_DIR / ("index.html" if route == "/" else route.lstrip("/"))
        if not file.is_file() or WEB_DIR not in file.resolve().parents:
            self.send_error(404)
            return
        content_type = "text/css" if file.suffix == ".css" else "application/javascript" if file.suffix == ".js" else "text/html"
        body = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_error(404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            return self.send_json(predict(body, self.models, self.schema))
        except (ValueError, TypeError, KeyError) as exc:
            return self.send_json({"error": str(exc)}, 400)


def app(environ, start_response):
    """WSGI entry point used by Gunicorn on Render."""
    setup_testing_defaults(environ)
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = urlparse(environ.get("PATH_INFO", "/")).path
    try:
        if method == "GET" and path == "/healthz":
            body, content_type, status = b'{"status":"ok"}', "application/json; charset=utf-8", "200 OK"
        elif method == "GET" and path == "/api/schema":
            _, schema = get_model_bundle()
            body = json.dumps(schema).encode()
            content_type, status = "application/json; charset=utf-8", "200 OK"
        elif method == "POST" and path == "/api/predict":
            length = int(environ.get("CONTENT_LENGTH") or 0)
            if length > 16_384:
                raise ValueError("Request body is too large.")
            payload = json.loads(environ["wsgi.input"].read(length) or b"{}")
            models, schema = get_model_bundle()
            body = json.dumps(predict(payload, models, schema)).encode()
            content_type, status = "application/json; charset=utf-8", "200 OK"
        elif method == "GET" and path in {"/", "/index.html", "/styles.css", "/app.js"}:
            filename = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
            body = (WEB_DIR / filename).read_bytes()
            content_type = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
            }[Path(filename).suffix]
            status = "200 OK"
        else:
            body, content_type, status = b'{"error":"Not found."}', "application/json; charset=utf-8", "404 Not Found"
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        body = json.dumps({"error": str(exc)}).encode()
        content_type, status = "application/json; charset=utf-8", "400 Bad Request"
    except FileNotFoundError:
        body, content_type, status = b'{"error":"App asset not found."}', "application/json; charset=utf-8", "404 Not Found"
    start_response(status, [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("X-Content-Type-Options", "nosniff"),
    ])
    return [body]


def main():
    print("Loading position-specific prediction models…", flush=True)
    Handler.models, Handler.schema = get_model_bundle()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Player snap predictor is running at http://127.0.0.1:8000", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
