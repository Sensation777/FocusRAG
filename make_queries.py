import json
from pathlib import Path

OUT = Path("outputs")
OVERWRITE = True

GLOBAL_QUERIES = [
    "What is the main idea of this lecture?",
    "Give an overview of this lecture.",
    "Summarize this lecture.",
]

TERMS = {
    "dlc-video-2-1-loss-and-risk": "expected risk",
}

TEMPLATES = {
    "definition": "What is {term}?",
    "mechanism": "How does {term} work?",
    "purpose": "Why do we use {term}?",
}

PURPOSE_OVERRIDE = {
    "overfitting": "How do we prevent overfitting?",
}

def write_json(path, obj):
    # Write a JSON file.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def make_query(video_id, qtype, term):
    # Build one query row.
    if qtype == "purpose" and term.lower() in PURPOSE_OVERRIDE:
        query = PURPOSE_OVERRIDE[term.lower()]
    else:
        query = TEMPLATES[qtype].format(term=term)
    return {
        "qid": (video_id + "_" + qtype + "_" + term).replace(" ", "_"),
        "video_id": video_id,
        "type": qtype,
        "term": term,
        "query": query,
    }

def make_video_queries(video_id, term):
    # Build definition, mechanism, and purpose queries for one video.
    rows = []
    for qtype in ["definition", "mechanism", "purpose"]:
        rows.append(make_query(video_id, qtype, term))
    return rows

def video_dirs():
    # Find processed videos that have an index folder.
    if not OUT.exists():
        return []
    return sorted([x for x in OUT.iterdir() if x.is_dir() and (x / "index").exists()])

def main():
    # Write global queries and per-video term queries.
    write_json(OUT / "eval" / "global_queries.json", GLOBAL_QUERIES)
    for folder in video_dirs():
        video_id = folder.name
        term = TERMS.get(video_id, "").strip()
        if not term:
            print("skip", video_id, "missing term")
            continue
        path = folder / "eval" / "queries.json"
        if path.exists() and not OVERWRITE:
            print("keep", path)
            continue
        write_json(path, make_video_queries(video_id, term))
        print("write", path, term)

if __name__ == "__main__":
    main()