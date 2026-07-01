import json
import random
from pathlib import Path
import pandas as pd

DATA = Path("outputs")
OUT = Path("outputs/r1_full_data_final")
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

FEATURES = [
    "score_r0_hybrid", "rank_r0_hybrid", "rank_r0_norm",
    "sim", "rank_original", "rank_norm", "ev1_emphasis", "ev2_emphasis",
    "score_v1", "score_v2", "rank_v1", "rank_v2",
    "is_global", "is_definition", "is_mechanism", "is_purpose",
    "ev1_x_is_global", "ev2_x_is_global",
    "ev1_x_is_definition", "ev2_x_is_definition",
    "ev1_x_is_mechanism", "ev2_x_is_mechanism",
    "ev1_x_is_purpose", "ev2_x_is_purpose",
]

def get_rank_score(item):
    score = item.get("rank_score", 0.0)
    return score

def read_jsonl(path):
    # Read a JSONL file into a list of rows.
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def write_json(path, obj):
    # Write a JSON object with pretty formatting.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def flags(qtype):
    # Convert a query type into binary indicator flags.
    qtype = (qtype or "").lower()
    return {
        "is_global": int(qtype == "global"),
        "is_definition": int(qtype == "definition"),
        "is_mechanism": int(qtype == "mechanism"),
        "is_purpose": int(qtype == "purpose"),
    }

def rank_map(candidates, score_col):
    # Assign rank positions from a score column.
    ordered = []
    for item in candidates:
        item = dict(item)
        item["rank_score"] = float(item.get(score_col, 0.0))
        ordered.append(item)
    ordered.sort(key=get_rank_score, reverse=True)
    out = {}
    for i, item in enumerate(ordered, 1):
        out[item["candidate_id"]] = i
    return out

def flatten_query(row):
    # Expand one query record into per-candidate training rows.
    candidates = row.get("topk", [])
    if not candidates:
        return []
    n = max(1, len(candidates))
    qtype = row.get("type", "unknown")
    f = flags(qtype)
    ranks = {
        "score_no_rerank": rank_map(candidates, "score_no_rerank"),
        "score_v1": rank_map(candidates, "score_v1"),
        "score_v2": rank_map(candidates, "score_v2"),
        "score_r0_hybrid": rank_map(candidates, "score_r0_hybrid"),
    }
    out = []
    for c in candidates:
        cid = c["candidate_id"]
        ev1 = float(c.get("ev1_emphasis", 0.0))
        ev2 = float(c.get("ev2_emphasis", 0.0))
        original_rank = int(c.get("rank_original", ranks["score_no_rerank"][cid]))
        item = {
            "video_id": row["video_id"],
            "query_id": row["qid"],
            "query": row["query"],
            "query_type": qtype,
            "term": row.get("term", ""),
            "candidate_id": cid,
            "modality": c.get("modality"),
            "slide_id": c.get("slide_id"),
            "subtitle_id": c.get("subtitle_id"),
            "rank_original": original_rank,
            "rank_norm": original_rank / float(n),
            "rank_no_rerank": ranks["score_no_rerank"][cid],
            "rank_v1": ranks["score_v1"][cid],
            "rank_v2": ranks["score_v2"][cid],
            "rank_r0_hybrid": ranks["score_r0_hybrid"][cid],
            "rank_r0_norm": ranks["score_r0_hybrid"][cid] / float(n),
            "sim": float(c.get("sim", c.get("score_no_rerank", 0.0))),
            "ev1_emphasis": ev1,
            "ev2_emphasis": ev2,
            "score_no_rerank": float(c.get("score_no_rerank", c.get("sim", 0.0))),
            "score_v1": float(c.get("score_v1", 0.0)),
            "score_v2": float(c.get("score_v2", 0.0)),
            "score_r0_hybrid": float(c.get("score_r0_hybrid", 0.0)),
            "y": int(c.get("y", 0)),
            "gt_set": " ".join([str(x) for x in row.get("gt_set", [])]),
        }
        item.update(f)
        for name in ["is_global", "is_definition", "is_mechanism", "is_purpose"]:
            item["ev1_x_" + name] = ev1 * f[name]
            item["ev2_x_" + name] = ev2 * f[name]
        out.append(item)
    return out

def make_sets(videos):
    # Split videos into train, val, and test sets.
    videos = list(dict.fromkeys(videos))
    random.Random(SEED).shuffle(videos)
    n_train = max(1, int(len(videos) * TRAIN_RATIO))
    n_val = max(1, int(len(videos) * VAL_RATIO)) if len(videos) > 2 else 0
    out = {}
    for i, video in enumerate(videos):
        if i < n_train:
            out[video] = "train"
        elif i < n_train + n_val:
            out[video] = "val"
        else:
            out[video] = "test"
    return out

def main():
    # Build the final training tables and metadata files.
    rows = []
    for path in sorted(DATA.glob("*/eval/candidates.jsonl")):
        for row in read_jsonl(path):
            rows.extend(flatten_query(row))
    if not rows:
        raise RuntimeError("No candidate rows found.")
    df = pd.DataFrame(rows)
    video_set = make_sets(df["video_id"].unique())
    df["set_name"] = df["video_id"].map(video_set)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "all.csv", index=False)
    for name in ["train", "val", "test"]:
        part = df[df["set_name"].eq(name)]
        part.to_csv(OUT / (name + ".csv"), index=False)
        print("write", name, len(part), "rows")
    write_json(OUT / "video_set.json", video_set)
    write_json(OUT / "feature_columns.json", FEATURES)

if __name__ == "__main__":
    main()