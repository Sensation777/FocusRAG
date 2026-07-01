import math

def ndcg(labels, gt_size, k):
    # Compute normalized discounted cumulative gain.
    if gt_size <= 0:
        return None
    best = 0.0
    for i in range(min(k, gt_size)):
        best += 1.0 / math.log2(i + 2)
    if best == 0:
        return None
    score = 0.0
    for i, label in enumerate(list(labels)[:k]):
        score += int(label) / math.log2(i + 2)
    return score / best

def top_slides(df, score_col, k):
    # Select the top unique slides by score.
    ranked = df.sort_values(score_col, ascending=False)
    if "slide_id" not in ranked.columns:
        return ranked.head(k)
    return ranked.dropna(subset=["slide_id"]).drop_duplicates("slide_id", keep="first").head(k)

def rank_table(df, score_col, k):
    # Summarize recall and nDCG for one ranked result table.
    rows = []
    for _, group in df.groupby(["video_id", "query_id"], sort=False):
        if "gt_set" in group.columns:
            value = group["gt_set"].iloc[0]
            if value is None or value != value:
                gt_size = 0
            elif isinstance(value, str):
                gt_size = 0
                for part in value.split():
                    if part.strip():
                        gt_size += 1
            elif isinstance(value, (list, tuple, set)):
                gt_size = len(value)
            else:
                gt_size = 0
        else:
            gt_size = int(group["y"].sum())

        if gt_size == 0:
            continue
        top = top_slides(group, score_col, k)
        labels = top["y"].astype(int).tolist()
        rows.append({
            "query_type": group["query_type"].iloc[0],
            "recall_at_k": int(sum(labels) > 0),
            "ndcg_at_k": ndcg(labels, gt_size, k),
        })

    def summarize(part_rows):
        if not part_rows:
            return {"num_queries": 0, "recall_at_k": 0.0, "ndcg_at_k": 0.0}
        recall_total = 0.0
        ndcg_total = 0.0
        ndcg_count = 0
        for row in part_rows:
            recall_total += float(row.get("recall_at_k", 0.0))
            value = row.get("ndcg_at_k")
            if value is not None:
                ndcg_total += float(value)
                ndcg_count += 1
        return {
            "num_queries": int(len(part_rows)),
            "recall_at_k": recall_total / len(part_rows),
            "ndcg_at_k": ndcg_total / ndcg_count if ndcg_count else 0.0,
        }
    out = summarize(rows)
    global_rows = []
    non_global_rows = []
    by_type = {}
    for row in rows:
        query_type = row["query_type"]
        if query_type == "global":
            global_rows.append(row)
        else:
            non_global_rows.append(row)
        if query_type not in by_type:
            by_type[query_type] = []
        by_type[query_type].append(row)
    out["global"] = summarize(global_rows)
    out["non_global"] = summarize(non_global_rows)
    out["by_type"] = {}
    for name, part_rows in by_type.items():
        out["by_type"][name] = summarize(part_rows)
    return out