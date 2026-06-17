import argparse
import json
import pickle
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from inference.feature_extractor import FeatureExtractor


REPO_ROOT = Path(__file__).resolve().parents[2]
CSIC_DIR = REPO_ROOT / "data" / "external" / "csic_2010"
OJS_LABELED_PATH = REPO_ROOT / "data" / "processed" / "v0.1.1" / "eda_cleaned_data.csv"
OUT_DIR = REPO_ROOT / "data" / "processed" / "v0.2.0"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"

HTTP_REQUEST_RE = re.compile(
    r"^(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(.+?)\s+HTTP/\d(?:\.\d)?$",
    re.IGNORECASE,
)


def parse_http_request_block(lines: list[str], label: int, source: str) -> dict | None:
    if not lines:
        return None

    match = HTTP_REQUEST_RE.match(lines[0].strip())
    if not match:
        return None

    method = match.group(1).upper()
    target = match.group(2).strip()
    parsed = urlsplit(target)
    path = parsed.path or target
    query = parsed.query

    headers: dict[str, str] = {}
    body_start = None
    for idx, line in enumerate(lines[1:], start=1):
        if line.strip() == "":
            body_start = idx + 1
            break
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip()] = value.strip()

    body = ""
    if body_start is not None and body_start < len(lines):
        body = "\n".join(lines[body_start:]).strip()

    return {
        "timestamp": "",
        "ip": "",
        "method": method,
        "path": path,
        "query": query,
        "headers": headers,
        "body": body,
        "label": label,
        "source": source,
    }


def iter_csic_requests(path: Path, label: int, source: str) -> Iterable[dict]:
    current: list[str] = []

    with path.open("r", encoding="latin-1", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if HTTP_REQUEST_RE.match(line.strip()):
                if current:
                    parsed = parse_http_request_block(current, label, source)
                    if parsed:
                        yield parsed
                current = [line]
            elif current:
                current.append(line)

    if current:
        parsed = parse_http_request_block(current, label, source)
        if parsed:
            yield parsed


def load_csic_requests() -> pd.DataFrame:
    normal_path = CSIC_DIR / "normalTrafficTraining.txt"
    anomalous_path = CSIC_DIR / "anomalousTrafficTest.txt"

    missing = [str(p) for p in [normal_path, anomalous_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing CSIC dataset files. Expected: " + ", ".join(missing)
        )

    rows = []
    rows.extend(iter_csic_requests(normal_path, label=0, source="csic_normal"))
    rows.extend(iter_csic_requests(anomalous_path, label=1, source="csic_anomalous"))
    return pd.DataFrame(rows)


def load_labeled_ojs_requests() -> pd.DataFrame:
    if not OJS_LABELED_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(OJS_LABELED_PATH)
    if "label" not in df.columns:
        return pd.DataFrame()

    df = df[df["label"].isin(["Normal", "Attack"])].copy()
    if df.empty:
        return pd.DataFrame()

    for col in ["timestamp", "ip", "method", "path", "query", "headers", "body"]:
        if col not in df.columns:
            df[col] = ""

    out = pd.DataFrame(
        {
            "timestamp": df["timestamp"].fillna(""),
            "ip": df["ip"].fillna(""),
            "method": df["method"].fillna("GET").astype(str).str.upper(),
            "path": df["path"].fillna("").astype(str),
            "query": df["query"].fillna("").astype(str),
            "headers": df["headers"].fillna("{}").astype(str),
            "body": df["body"].fillna("").astype(str),
            "label": (df["label"].str.lower() == "attack").astype(int),
            "source": "ojs_labeled",
        }
    )
    return out


def build_synthetic_ojs_requests() -> pd.DataFrame:
    normal_targets = [
        "/index.php/index",
        "/index.php/index/login",
        "/index.php/index/issue/archive",
        "/index.php/index/user/register",
        "/index.php/index/$$$call$$$/page/page/css?name=stylesheet",
        "/index.php/index/$$$call$$$/page/page/js?name=script",
        "/index.php/index/$$$call$$$/page/page/css?name=font",
        "/index.php/index/$$$call$$$/page/page/js?name=bootstrap",
        "/index.php/index/about",
        "/index.php/index/catalog/category",
        "/index.php/index/information/readers",
        "/index.php/index/information/authors",
        "/index.php/index/information/librarians",
    ]
    search_terms = [
        "open+journal",
        "open+journal+systems",
        "editorial+team",
        "author+guidelines",
        "peer+review",
        "volume+1",
        "publication+ethics",
        "data+privacy",
        "article+pdf",
        "conference+proceedings",
        "submission+status",
        "jurnal+ilmiah",
        "capstone+research",
        "security+analysis",
        "machine+learning",
        "web+application",
    ]
    normal_targets.extend(
        f"/index.php/index/search/search?query={term}" for term in search_terms
    )
    normal_targets.extend(
        f"/index.php/index/issue/archive?issuesPage={page}" for page in range(1, 8)
    )
    normal_targets.extend(
        f"/index.php/index/search/search?authors={author}&title=&abstract=&galleyFullText=&discipline=&subject=&type=&coverage=&indexTerms=&dateFromMonth=&dateFromDay=&dateFromYear=&dateToMonth=&dateToDay=&dateToYear=&orderBy=score&orderDir=desc&searchPage={page}"
        for page in range(1, 5)
        for author in ["", "admin", "editor", "researcher"]
    )
    normal_targets.extend(
        f"/index.php/index/article/view/{article_id}" for article_id in range(1, 25)
    )
    normal_targets.extend(
        f"/index.php/index/article/download/{article_id}/{article_id + 10}"
        for article_id in range(1, 25)
    )

    attack_paths = [
        "/index.php/index/search/search?query=%27%20OR%201%3D1--",
        "/index.php/index/login/signIn?username=admin%27--&password=x",
        "/index.php/index/search/search?query=1%20UNION%20SELECT%20username,password%20FROM%20users",
        "/index.php/../../../../etc/passwd",
        "/index.php/index?file=../../../../etc/passwd",
        "/index.php/index?cmd=cat%20/etc/passwd",
        "/index.php/index?name=%3Cscript%3Ealert(1)%3C/script%3E",
        "/.env",
        "/phpmyadmin/index.php",
        "/wp-admin/",
        "/index.php/index?x=%252e%252e%252f%252e%252e%252fetc%252fpasswd",
    ]

    rows = []
    normal_headers = [
        {"User-Agent": "Mozilla/5.0", "Accept": "text/html"},
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept": "text/html,application/xhtml+xml",
        },
        {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64)",
            "Accept": "text/html,*/*",
        },
        {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept": "text/css,*/*",
        },
    ]
    attack_headers = [
        {"User-Agent": "OWASP ZAP"},
        {"User-Agent": "sqlmap/1.8"},
        {"User-Agent": "Mozilla/5.0"},
        {"User-Agent": "Nikto"},
    ]

    for target in normal_targets:
        split = urlsplit(target)
        for headers in normal_headers:
            rows.append(
                {
                    "timestamp": "",
                    "ip": "",
                    "method": "GET",
                    "path": split.path,
                    "query": split.query,
                    "headers": headers,
                    "body": "",
                    "label": 0,
                    "source": "synthetic_ojs_normal",
                }
            )

    normal_posts = [
        (
            "/index.php/index/login/signIn",
            "username=author&password=correct-horse&remember=1",
        ),
        (
            "/index.php/index/user/register",
            "username=newauthor&email=author%40example.com&givenName=Ana&familyName=Researcher",
        ),
        (
            "/index.php/index/search/search",
            "query=open+journal&authors=&title=&abstract=&dateFromYear=&dateToYear=",
        ),
    ]
    for target, body in normal_posts:
        split = urlsplit(target)
        for headers in normal_headers:
            rows.append(
                {
                    "timestamp": "",
                    "ip": "",
                    "method": "POST",
                    "path": split.path,
                    "query": split.query,
                    "headers": headers,
                    "body": body,
                    "label": 0,
                    "source": "synthetic_ojs_normal",
                }
            )

    for target in attack_paths:
        split = urlsplit(target)
        for headers in attack_headers:
            rows.append(
                {
                    "timestamp": "",
                    "ip": "",
                    "method": "GET",
                    "path": split.path,
                    "query": split.query,
                    "headers": headers,
                    "body": "",
                    "label": 1,
                    "source": "synthetic_ojs_attack",
                }
            )

    return pd.DataFrame(rows)


def normalize_headers_for_dedup(value) -> str:
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def build_raw_dataset() -> pd.DataFrame:
    parts = [load_csic_requests(), load_labeled_ojs_requests(), build_synthetic_ojs_requests()]
    raw = pd.concat([part for part in parts if not part.empty], ignore_index=True)

    raw["headers_dedup"] = raw["headers"].apply(normalize_headers_for_dedup)
    raw = raw.drop_duplicates(
        subset=["method", "path", "query", "body", "headers_dedup", "label"]
    ).drop(columns=["headers_dedup"])

    return raw.reset_index(drop=True)


def extract_feature_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    extractor = FeatureExtractor()
    feature_names = extractor.get_feature_names()

    records = []
    for row in raw.to_dict(orient="records"):
        features = extractor.extract_from_raw(row)
        records.append({name: features.get(name, 0) for name in feature_names})

    X = pd.DataFrame(records, columns=feature_names)
    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    y = raw["label"].astype(int)
    return X, y


def build_sample_weights(sources: pd.Series, labels: pd.Series) -> np.ndarray:
    weights = np.ones(len(sources), dtype=float)
    source_values = sources.astype(str)
    label_values = labels.astype(int)

    weights[source_values.eq("ojs_labeled")] = 3.0
    weights[source_values.eq("synthetic_ojs_attack")] = 8.0
    weights[source_values.eq("synthetic_ojs_normal")] = 14.0
    weights[source_values.eq("ojs_labeled") & label_values.eq(0)] = 4.0

    return weights


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: np.ndarray | None = None,
) -> XGBClassifier:
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = max(neg / max(pos, 1), 0.1)

    model = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.2,
        reg_alpha=0.05,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model


def evaluate(model: XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Normal", "Attack"], output_dict=True
        ),
    }


def smoke_test(model: XGBClassifier) -> list[dict]:
    extractor = FeatureExtractor()
    feature_names = extractor.get_feature_names()
    cases = [
        {
            "name": "normal_ojs_search",
            "expected": 0,
            "request": {
                "method": "GET",
                "path": "/index.php/index/search/search",
                "query": "query=open+journal",
                "headers": {"User-Agent": "Mozilla/5.0"},
                "body": "",
            },
        },
        {
            "name": "sql_injection",
            "expected": 1,
            "request": {
                "method": "GET",
                "path": "/index.php/index/search/search",
                "query": "id=1%20union%20select%20username,password%20from%20users",
                "headers": {"User-Agent": "Mozilla/5.0"},
                "body": "",
            },
        },
        {
            "name": "xss",
            "expected": 1,
            "request": {
                "method": "GET",
                "path": "/index.php/index/search/search",
                "query": "q=%3Cscript%3Ealert(1)%3C/script%3E",
                "headers": {"User-Agent": "Mozilla/5.0"},
                "body": "",
            },
        },
        {
            "name": "path_traversal",
            "expected": 1,
            "request": {
                "method": "GET",
                "path": "/index.php/../../../../etc/passwd",
                "query": "",
                "headers": {"User-Agent": "Mozilla/5.0"},
                "body": "",
            },
        },
        {
            "name": "zap_scanner",
            "expected": 1,
            "request": {
                "method": "GET",
                "path": "/index.php",
                "query": "page=home",
                "headers": {"User-Agent": "OWASP ZAP"},
                "body": "",
            },
        },
    ]

    results = []
    for case in cases:
        features = extractor.extract_from_raw(case["request"])
        X = pd.DataFrame([{name: features.get(name, 0) for name in feature_names}])
        pred = int(model.predict(X)[0])
        proba = float(model.predict_proba(X)[0][1])
        results.append(
            {
                "name": case["name"],
                "expected": case["expected"],
                "prediction": pred,
                "attack_probability": round(proba, 4),
                "passed": pred == case["expected"],
            }
        )
    return results


def save_outputs(
    raw: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    model: XGBClassifier,
    metrics: dict,
    smoke_results: list[dict],
    version: str,
) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_out = raw.copy()
    raw_out["headers"] = raw_out["headers"].apply(normalize_headers_for_dedup)
    raw_path = OUT_DIR / "raw_http_requests.csv"
    features_path = OUT_DIR / "features_raw_dataset.csv"
    model_path = MODELS_DIR / f"attack-detection-{version}.pkl"
    metadata_path = MODELS_DIR / f"attack-detection-{version}-metadata.json"
    report_path = REPORTS_DIR / f"attack-detection-{version}-report.json"

    raw_out.to_csv(raw_path, index=False)
    features_out = X.copy()
    features_out["label"] = y.values
    features_out.to_csv(features_path, index=False)

    with model_path.open("wb") as handle:
        pickle.dump(model, handle)

    source_counts = raw.groupby(["source", "label"]).size().unstack(fill_value=0)
    metadata = {
        "model_name": "XGBoost raw HTTP request detector",
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path.relative_to(REPO_ROOT)),
        "feature_count": len(X.columns),
        "feature_names": X.columns.tolist(),
        "dataset_rows": int(len(raw)),
        "label_counts": {
            "Normal": int((y == 0).sum()),
            "Attack": int((y == 1).sum()),
        },
        "source_counts": source_counts.to_dict(orient="index"),
        "metrics": {k: v for k, v in metrics.items() if k != "classification_report"},
        "smoke_tests": smoke_results,
        "notes": [
            "Trained on raw request features from FeatureExtractor; no scaler/SelectKBest is required at inference.",
            "CSIC 2010 provides the external HTTP request base; OJS labeled rows and synthetic OJS examples adapt the model to this project.",
            "IP-derived label leakage features from v0.1.1 are intentionally removed.",
        ],
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report_path.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "classification_report": metrics["classification_report"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return {
        "raw_path": str(raw_path),
        "features_path": str(features_path),
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "report_path": str(report_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Retrain HTTP attack detector v0.2")
    parser.add_argument("--version", default="v0.2.0")
    args = parser.parse_args()

    raw = build_raw_dataset()
    X, y = extract_feature_frame(raw)
    X_train, X_test, y_train, y_test, source_train, source_test = train_test_split(
        X, y, raw["source"], test_size=0.2, random_state=42, stratify=y
    )

    sample_weight = build_sample_weights(source_train, y_train)
    model = train_model(X_train, y_train, sample_weight)
    metrics = evaluate(model, X_test, y_test)
    smoke_results = smoke_test(model)
    outputs = save_outputs(raw, X, y, model, metrics, smoke_results, args.version)

    print(json.dumps({"metrics": metrics, "smoke_tests": smoke_results, "outputs": outputs}, indent=2))

    if not all(item["passed"] for item in smoke_results):
        raise SystemExit("Smoke tests failed")


if __name__ == "__main__":
    main()
