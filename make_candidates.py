import json
from pathlib import Path
import numpy as np
from metrics import gt_global, gt_term
from reranker import EmphasisReranker
from reranker_v2 import WindowBasedEmphasisReranker

DATA = Path("outputs")
GLOBAL_FILE = Path("outputs/eval/global_queries.json")
K = 20
GT = 3
MIN_SEC = 5.0
WINDOW = 2
DECAY = 1.0
LIMIT = 0
SKIP_DONE = True
TEXT_MODEL = "BAAI/bge-m3"
IMAGE_MODEL = "clip-ViT-B-32"
ALPHA = 0.8

def get_score(row):
    return row["score"]

def hybrid_score(query_type, score_v1, score_v2):
    # Use global emphasis for global queries and local emphasis otherwise.
    if query_type == "global":
        return score_v1
    return score_v2

def read_json(path, default=None):
    # Read JSON from disk or return a default value.
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, obj):
    # Write a JSON object with stable formatting.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def write_jsonl(path, rows):
    # Write one JSON object per line.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def srt_to_seconds(text):
    # Convert an SRT timestamp to seconds.
    h, m, rest = text.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

def to_seconds(value):
    # Convert common time formats to seconds when possible.
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if ":" in value and "," in value:
            try:
                return srt_to_seconds(value)
            except Exception:
                return None
        try:
            return float(value)
        except Exception:
            return None
    return None

def get_subtitle_fields(item):
    # Extract subtitle id, start, end, and text from one item.
    if isinstance(item, dict):
        sid = item.get("subtitle_id")
        if sid is not None:
            try:
                sid = int(sid)
            except Exception:
                pass
        start = to_seconds(item.get("start_time"))
        end = to_seconds(item.get("end_time", item.get("endt_time")))
        return sid, start, end, item.get("text", "") or ""
    if isinstance(item, (list, tuple)) and len(item) >= 4:
        sid = item[0]
        try:
            sid = int(sid)
        except Exception:
            pass
        return sid, to_seconds(item[1]), to_seconds(item[2]), item[-1] or ""
    return None, None, None, ""

def get_slide_fields(item):
    # Extract slide id, times, image path, and text from one item.
    if isinstance(item, dict):
        sid = item.get("slide_id")
        if sid is not None:
            try:
                sid = int(sid)
            except Exception:
                pass
        return sid, to_seconds(item.get("start_time")), to_seconds(item.get("end_time")), item.get("image_path"), item.get("text", "") or ""
    return None, None, None, None, ""

def sub_to_slide(subtitle_item, slide_items):
    # Map a subtitle item to the slide that contains its start time.
    _, start, _, _ = get_subtitle_fields(subtitle_item)
    if start is None:
        return None
    for slide in slide_items:
        sid, a, b, _, _ = get_slide_fields(slide)
        if sid is not None and a is not None and b is not None and a <= start < b:
            return sid
    return None

def skip_first_slide(path):
    # Detect paths that point to the opening slide image.
    path = str(path).lower()
    return path.endswith("__slide_0000.jpg") or path.endswith("slide_000.jpg") or path.endswith("slide_0000.jpg")

def load_npy(path):
    # Load a NumPy array from disk.
    return np.load(path, allow_pickle=True)

def load_npy_list(path):
    # Load a NumPy object array and convert it to a Python list.
    return np.load(path, allow_pickle=True).tolist()

def normalize_rows(matrix):
    # L2-normalize each row of a matrix.
    matrix = np.asarray(matrix, dtype="float32")
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return matrix / denom

def cosine_search(query, model, embeddings, k):
    # Search embeddings with cosine similarity and return top matches.
    if len(embeddings) == 0:
        return []
    query_vec = model.encode([query], normalize_embeddings=True).astype("float32")[0]
    scores = normalize_rows(embeddings).dot(query_vec)
    limit = min(int(k), len(scores))
    if limit <= 0:
        return []
    idx = np.argpartition(-scores, limit - 1)[:limit]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]

def resolve_sentence_model(model_name):
    # Resolve a cached sentence-transformer model path when available.
    root = Path.home() / ".cache" / "huggingface" / "hub"
    names = ["models--" + model_name.replace("/", "--")]
    if "/" not in model_name:
        names.insert(0, "models--sentence-transformers--" + model_name)
    for name in names:
        snap_dir = root / name / "snapshots"
        if not snap_dir.exists():
            continue
        for path in sorted(snap_dir.iterdir()):
            if path.is_dir() and ((path / "modules.json").exists() or (path / "config_sentence_transformers.json").exists()):
                return str(path)
    return model_name

def load_sentence_model(model_name):
    # Load a sentence transformer model from cache or by name.
    from sentence_transformers import SentenceTransformer
    model_path = resolve_sentence_model(model_name)
    try:
        return SentenceTransformer(model_path, local_files_only=True)
    except TypeError:
        return SentenceTransformer(model_path)

def get_candidate_id(item):
    # Build a stable candidate id from the item modality and content.
    kind = item.get("modality")
    content = item.get("content")
    if kind == "text":
        sid, a, b, text = get_subtitle_fields(content)
        return "text:" + str(sid)
    if kind == "image":
        return "image:" + Path(str(content)).stem
    sid, a, b, img, text = get_slide_fields(content)
    return "slide:" + str(sid)

def get_ids(item, slides, img2slide):
    # Resolve slide and subtitle ids for a candidate item.
    kind = item.get("modality")
    content = item.get("content")
    slide_id = None
    subtitle_id = None
    if kind == "text":
        subtitle_id, a, b, text = get_subtitle_fields(content)
        slide_id = sub_to_slide(content, slides)
    elif kind == "image":
        slide_id = img2slide.get(str(content))
    else:
        slide_id, a, b, img, text = get_slide_fields(content)
    return slide_id, subtitle_id

def load_video(video_dir):
    # Load the precomputed index files for one video.
    index_dir = video_dir / "index"
    names = [
        "text_metadata.npy", "text_embeddings.npy",
        "image_metadata.npy", "image_embeddings.npy",
        "slide_text_metadata.npy", "slide_text_embeddings.npy",
    ]
    for name in names:
        if not (index_dir / name).exists():
            return None
    data = {}
    data["text_meta"] = load_npy_list(index_dir / "text_metadata.npy")
    data["text_emb"] = load_npy(index_dir / "text_embeddings.npy")
    data["image_meta"] = load_npy_list(index_dir / "image_metadata.npy")
    data["image_emb"] = load_npy(index_dir / "image_embeddings.npy")
    data["slides"] = load_npy_list(index_dir / "slide_text_metadata.npy")
    data["slide_emb"] = load_npy(index_dir / "slide_text_embeddings.npy")
    return data

def make_maps(data):
    # Build lookup maps for subtitle text and slide metadata.
    subid2text = {}
    img2text = {}
    img2slideids = {}
    img2slide = {}
    for item in data["text_meta"]:
        sid, a, b, text = get_subtitle_fields(item)
        if sid is not None:
            subid2text[int(sid)] = text
    for slide in data["slides"]:
        sid, a, b, img, text = get_slide_fields(slide)
        if img:
            img2text[str(img)] = text or ""
            img2slide[str(img)] = sid
            if isinstance(slide, dict):
                img2slideids[str(img)] = [int(x) for x in slide.get("subtitle_ids", [])]
            else:
                img2slideids[str(img)] = []
    return subid2text, img2text, img2slideids, img2slide

def search_candidates(query, qtype, data, text_model, image_model):
    # Collect the initial candidate set for one query.
    rows = []
    if qtype == "global":
        hits = cosine_search(query, text_model, data["slide_emb"], len(data["slides"]))
        for idx, score in hits:
            slide = data["slides"][idx]
            sid, start, end, img, text = get_slide_fields(slide)
            if start is None or end is None:
                continue
            if end - start < MIN_SEC:
                continue
            rows.append({"modality": "slide_text", "score": score, "content": slide})
            if len(rows) >= K:
                break
        return rows

    for idx, score in cosine_search(query, text_model, data["text_emb"], K):
        rows.append({"modality": "text", "score": score, "content": data["text_meta"][idx]})
    for idx, score in cosine_search(query, image_model, data["image_emb"], K):
        path = str(data["image_meta"][idx])
        if not skip_first_slide(path):
            rows.append({"modality": "image", "score": score, "content": path})
    rows.sort(key=get_score, reverse=True)
    return rows[:K]

def attach_scores(candidates, reranker_v1, reranker_v2):
    # Score the same candidates with final V1 and final V2 rerankers.
    rows_v1 = []
    rows_v2 = []
    for item in candidates:
        cid = get_candidate_id(item)
        v1_item = dict(item)
        v2_item = dict(item)
        v1_item["candidate_id"] = cid
        v2_item["candidate_id"] = cid
        rows_v1.append(v1_item)
        rows_v2.append(v2_item)

    scored_v1 = reranker_v1.rerank(rows_v1, alpha=ALPHA)
    scored_v2 = reranker_v2.rerank(rows_v2, alpha=ALPHA, use_v2=True)
    return (
        {item["candidate_id"]: item for item in scored_v1},
        {item["candidate_id"]: item for item in scored_v2},
    )

def score_rows(candidates, qtype, reranker_v1, reranker_v2, slides, img2slide, gt):
    # Score candidates and attach labels and metadata.
    scored_v1, scored_v2 = attach_scores(candidates, reranker_v1, reranker_v2)
    rows = []
    for rank, item in enumerate(candidates, 1):
        candidate_id = get_candidate_id(item)
        v1 = scored_v1[candidate_id]
        v2 = scored_v2[candidate_id]
        slide_id, subtitle_id = get_ids(item, slides, img2slide)
        sim = float(item.get("score", 0.0))
        ev1 = float(v1.get("details", {}).get("emphasis", 0.0))
        ev2 = float(v2.get("details", {}).get("emphasis", 0.0))
        score_v1 = float(v1.get("final_score", ALPHA * sim + (1.0 - ALPHA) * ev1))
        score_v2 = float(v2.get("final_score", ALPHA * sim + (1.0 - ALPHA) * ev2))
        rows.append({
            "candidate_id": candidate_id,
            "modality": item.get("modality"),
            "slide_id": slide_id,
            "subtitle_id": subtitle_id,
            "rank_original": rank,
            "sim": sim,
            "ev1_emphasis": ev1,
            "ev2_emphasis": ev2,
            "score_no_rerank": sim,
            "score_v1": score_v1,
            "score_v2": score_v2,
            "score_r0_hybrid": hybrid_score(qtype, score_v1, score_v2),
            "y": int(slide_id in gt) if slide_id is not None else 0,
        })
    return rows

def run_video(video_dir, global_queries, text_model, image_model):
    # Generate candidate rankings for one video.
    data = load_video(video_dir)
    if data is None:
        return 0
    video_id = video_dir.name
    subid2text, img2text, img2slideids, img2slide = make_maps(data)
    reranker_v1 = EmphasisReranker()
    reranker_v1.set_sub_text(subid2text)
    reranker_v1.set_img_text(img2text)
    reranker_v2 = WindowBasedEmphasisReranker(window_size=WINDOW, decay_rate=DECAY)
    reranker_v2.set_sub_text(subid2text)
    reranker_v2.set_img_text(img2text)
    reranker_v2.set_img_ids(img2slideids)
    queries = read_json(video_dir / "eval" / "queries.json", []) or []
    for i, q in enumerate(global_queries):
        queries.append({"qid": video_id + "_global_" + str(i + 1), "query": q, "type": "global", "term": ""})
    out_rows = []
    for q in queries:
        qtype = q.get("type", "unknown")
        if qtype == "global":
            gt = gt_global(data["slides"], top_m=GT, min_duration=MIN_SEC)
        else:
            gt = gt_term(data["slides"], q.get("term", ""), top_m=GT)
        candidates = search_candidates(q["query"], qtype, data, text_model, image_model)
        out_rows.append({
            "video_id": video_id,
            "qid": q["qid"],
            "query": q["query"],
            "type": qtype,
            "term": q.get("term", ""),
            "candidate_k": K,
            "gt_set": sorted(gt),
            "topk": score_rows(candidates, qtype, reranker_v1, reranker_v2, data["slides"], img2slide, gt),
        })
    write_jsonl(video_dir / "eval" / "candidates.jsonl", out_rows)
    return sum([len(x["topk"]) for x in out_rows])

def main():
    # Run candidate generation for every available video.
    text_model = load_sentence_model(TEXT_MODEL)
    image_model = load_sentence_model(IMAGE_MODEL)
    global_queries = read_json(GLOBAL_FILE, []) or []
    video_dirs = [x for x in sorted(DATA.iterdir()) if x.is_dir() and (x / "index").exists()]
    if LIMIT:
        video_dirs = video_dirs[:LIMIT]
    for video_dir in video_dirs:
        out_file = video_dir / "eval" / "candidates.jsonl"
        if SKIP_DONE and out_file.exists():
            print("skip", video_dir.name)
            continue
        try:
            count = run_video(video_dir, global_queries, text_model, image_model)
            print("done", video_dir.name, count)
        except Exception as e:
            print("error", video_dir.name, e)

if __name__ == "__main__":
    main()