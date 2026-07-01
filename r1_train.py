import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ranking_metrics import rank_table, top_slides

DATA = Path("outputs/r1_full_data_final")
OUT = Path("outputs/r1_full_model_final")
K = 3

def read_json(path, default=None):
    # Read JSON from disk or fall back to a default value.
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, obj):
    # Write a JSON object with pretty formatting.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def read_table(path):
    # Read a CSV table when it exists.
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)

def load_features():
    # Load the feature column list used for training.
    return read_json(DATA / "feature_columns.json", []) or []

def add_r1_score(model, df, features):
    # Add learned R1 scores to a dataframe.
    out = df.copy()
    out["score_r1_learned"] = model.predict_proba(out[features])[:, 1]
    out["score_r1_full"] = out["score_r1_learned"]
    return out

def cls_metrics(df):
    # Compute basic classification metrics for the reranker.
    y = df["y"].astype(int).to_numpy()
    p = np.clip(df["score_r1_learned"].to_numpy(), 1e-6, 1 - 1e-6)
    return {
        "bce": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "positive_rate": float(y.mean()),
    }

def evaluate(df):
    # Summarize ranking and classification results for one split.
    return {
        "num_rows": int(len(df)),
        "num_queries": int(df[["video_id", "query_id"]].drop_duplicates().shape[0]),
        "classification": cls_metrics(df),
        "no_rerank": rank_table(df, "score_no_rerank", K),
        "v1": rank_table(df, "score_v1", K),
        "v2": rank_table(df, "score_v2", K),
        "r0_hybrid": rank_table(df, "score_r0_hybrid", K),
        "r1_full": rank_table(df, "score_r1_full", K),
    }

def save_topk(df, path):
    # Save the top-k ranked slides for each query.
    rows = []
    for _, group in df.groupby(["video_id", "query_id"], sort=False):
        for rank, row in enumerate(top_slides(group, "score_r1_full", K).itertuples(), 1):
            rows.append({
                "video_id": row.video_id,
                "query_id": row.query_id,
                "query_type": row.query_type,
                "rank": rank,
                "candidate_id": row.candidate_id,
                "slide_id": int(row.slide_id),
                "modality": row.modality,
                "y": int(row.y),
                "score_r1_full": float(row.score_r1_full),
            })
    pd.DataFrame(rows).to_csv(path, index=False)

def main():
    # Train the final reranker and export predictions and metrics.
    features = load_features()
    data = {}
    for name in ["train", "val", "test"]:
        data[name] = read_table(DATA / (name + ".csv"))
    train = data["train"]
    if train.empty:
        raise RuntimeError("Missing train.csv.")
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])
    model.fit(train[features], train["y"].astype(int))
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, OUT / "r1_full_logreg.joblib")
    metrics = {"k": K, "feature_columns": features, "sets": {}}
    for name in ["train", "val", "test"]:
        df = data[name]
        if df.empty:
            metrics["sets"][name] = {"num_rows": 0}
            continue
        scored = add_r1_score(model, df, features)
        scored.to_csv(OUT / (name + "_predictions.csv"), index=False)
        save_topk(scored, OUT / (name + "_top" + str(K) + "_r1_full.csv"))
        metrics["sets"][name] = evaluate(scored)
    write_json(OUT / "metrics.json", metrics)
    print("write", OUT)

if __name__ == "__main__":
    main()