import json
import re
from pathlib import Path
import cv2
import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from skimage.metrics import structural_similarity as ssim

VIDEO = Path("xxx.mp4")
SRT = Path("xxx.srt")
OUT = Path("outputs")
VIDEO_ID = ""

TEXT_MODEL = "BAAI/bge-m3"
IMAGE_MODEL = "clip-ViT-B-32"

SSIM = 0.93
STEP = 30
BATCH = 16
FORCE = False
LOCAL_ONLY = True

def video_id(path):
    # Turn a video or subtitle filename into a clean video id.
    stem = Path(path).stem
    stem = re.sub(r"^\s*Mediaserver\s*-\s*", "", stem, flags=re.I)
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
    return stem or "video"

def read_json(path):
    # Read a JSON file.
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, obj):
    # Write a JSON file with stable formatting.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def srt_time_to_seconds(text):
    # Convert an SRT timestamp to seconds.
    h, m, rest = text.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

def to_seconds(value):
    # Convert common time formats to seconds.
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if ":" in value and "," in value:
            return srt_time_to_seconds(value)
        return float(value)
    raise TypeError("Unsupported time value: " + repr(value))

def clear_folder(folder):
    # Remove files and subfolders inside one generated folder.
    if not folder.exists():
        return
    for path in folder.rglob("*"):
        if path.is_file():
            path.unlink()
    for path in sorted([x for x in folder.rglob("*") if x.is_dir()], reverse=True):
        try:
            path.rmdir()
        except OSError:
            pass

def scene_changed(frame_a, frame_b):
    # Decide whether two frames are different enough to start a new slide.
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    score = ssim(gray_a, gray_b)
    return score < SSIM, float(score)

def save_slide(slides_dir, vid, slide_id, frame):
    # Save one slide image and return its path.
    name = vid + "__slide_" + str(slide_id).zfill(4) + ".jpg"
    path = slides_dir / name
    cv2.imwrite(str(path), frame)
    return path

def make_frames(video_path, vid):
    # Extract slide-like frames from one lecture video.
    video_path = Path(video_path)
    video_dir = OUT / vid
    slides_dir = video_dir / "slides_ssim"
    slides_json = video_dir / "slides.json"
    if slides_json.exists() and slides_dir.exists() and not FORCE:
        print("skip", slides_json)
        return read_json(slides_json)
    if not video_path.exists():
        if slides_json.exists():
            print("read", slides_json)
            return read_json(slides_json)
        raise FileNotFoundError("Video not found: " + str(video_path))
    if FORCE:
        clear_folder(slides_dir)
        if slides_json.exists():
            slides_json.unlink()
    slides_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise RuntimeError("Invalid FPS: " + str(video_path))
    ok, prev = cap.read()
    if not ok:
        raise RuntimeError("Cannot read first frame: " + str(video_path))
    frame_id = 0
    slide_id = 0
    first_path = save_slide(slides_dir, vid, slide_id, prev)
    slides = [{
        "video_id": vid,
        "slide_id": slide_id,
        "start_time": 0.0,
        "end_time": None,
        "image_path": str(first_path),
        "ssim_score": None,
        "frame_id": 0,
    }]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1
        if frame_id % STEP != 0:
            continue
        changed, score = scene_changed(prev, frame)
        if changed:
            slides[-1]["end_time"] = frame_id / fps
            slide_id += 1
            slide_path = save_slide(slides_dir, vid, slide_id, frame)
            slides.append({
                "video_id": vid,
                "slide_id": slide_id,
                "start_time": frame_id / fps,
                "end_time": None,
                "image_path": str(slide_path),
                "ssim_score": score,
                "frame_id": frame_id,
            })
        prev = frame

    slides[-1]["end_time"] = frame_id / fps
    cap.release()
    write_json(slides_json, slides)
    print("write", slides_json, "slides", len(slides))
    return slides

def parse_srt(path, vid):
    # Parse an SRT file into subtitle rows.
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\n\s*\n", text.strip())
    rows = []
    for block in blocks:
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        if len(lines) < 3 or not lines[0].isdigit() or " --> " not in lines[1]:
            continue
        start_text, end_text = lines[1].split(" --> ", 1)
        caption = " ".join(lines[2:]).strip()
        if not caption:
            continue
        rows.append({
            "video_id": vid,
            "subtitle_id": int(lines[0]),
            "start_time": srt_time_to_seconds(start_text),
            "end_time": srt_time_to_seconds(end_text),
            "text": caption,
        })
    return rows

def make_subtitles(srt_path, vid):
    # Build inter/subtitles.json.
    srt_path = Path(srt_path)
    out_json = OUT / vid / "inter" / "subtitles.json"
    if out_json.exists() and not FORCE:
        print("skip", out_json)
        return read_json(out_json)
    if not srt_path.exists():
        raise FileNotFoundError("SRT not found: " + str(srt_path))
    rows = parse_srt(srt_path, vid)
    if not rows:
        raise RuntimeError("No subtitles parsed from: " + str(srt_path))
    write_json(out_json, rows)
    print("write", out_json, "subtitles", len(rows))
    return rows

def align_slides(slides, subtitles, vid):
    # Build inter/slide_texts.json from slide and subtitle timestamps.
    out_json = OUT / vid / "inter" / "slide_texts.json"
    if out_json.exists() and not FORCE:
        print("skip", out_json)
        return read_json(out_json)
    subtitles = sorted(subtitles, key=lambda x: float(x["start_time"]))
    rows = []
    sub_i = 0
    for slide in sorted(slides, key=lambda x: float(x["start_time"])):
        start = to_seconds(slide["start_time"])
        end = to_seconds(slide["end_time"])
        while sub_i < len(subtitles) and to_seconds(subtitles[sub_i]["start_time"]) < start:
            sub_i += 1
        j = sub_i
        texts = []
        subtitle_ids = []
        while j < len(subtitles) and to_seconds(subtitles[j]["start_time"]) < end:
            texts.append(subtitles[j].get("text", "") or "")
            subtitle_ids.append(subtitles[j].get("subtitle_id"))
            j += 1
        rows.append({
            "video_id": vid,
            "slide_id": slide.get("slide_id"),
            "start_time": start,
            "end_time": end,
            "image_path": slide.get("image_path"),
            "text": " ".join(texts).strip(),
            "subtitle_ids": [x for x in subtitle_ids if x is not None],
        })
    write_json(out_json, rows)
    print("write", out_json, "slides", len(rows))
    return rows

def cached_model_path(model_name):
    # Resolve a local Hugging Face snapshot when it exists.
    root = Path.home() / ".cache" / "huggingface" / "hub"
    names = ["models--" + model_name.replace("/", "--")]
    if "/" not in model_name:
        names.insert(0, "models--sentence-transformers--" + model_name)
    for name in names:
        snap_dir = root / name / "snapshots"
        if not snap_dir.exists():
            continue
        for path in sorted(snap_dir.iterdir()):
            if path.is_dir():
                return str(path)
    return model_name

def load_model(model_name):
    # Load a SentenceTransformer model.
    model_path = cached_model_path(model_name) if LOCAL_ONLY else model_name
    try:
        return SentenceTransformer(model_path, local_files_only=LOCAL_ONLY)
    except TypeError:
        return SentenceTransformer(model_path)

def index_exists(index_dir, prefix):
    # Check whether a complete embedding + metadata + FAISS index exists.
    return (
        (index_dir / (prefix + "_embeddings.npy")).exists()
        and (index_dir / (prefix + "_metadata.npy")).exists()
        and (index_dir / (prefix + "_index.faiss")).exists()
    )

def save_index(embeddings, path):
    # Save cosine-ready embeddings with an inner-product FAISS index.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    data = faiss.serialize_index(index)
    path.write_bytes(data.tobytes())

def load_index(path):
    # Load a FAISS index through Python bytes so Unicode paths work on Windows.
    data = np.frombuffer(Path(path).read_bytes(), dtype="uint8")
    return faiss.deserialize_index(data)

def encode_texts(model, texts):
    # Encode a list of text strings.
    emb = model.encode(texts, normalize_embeddings=True, batch_size=BATCH, show_progress_bar=True)
    return np.asarray(emb, dtype="float32")

def make_text_index(subtitles, index_dir, model):
    # Build subtitle text embeddings and index.
    emb_path = index_dir / "text_embeddings.npy"
    meta_path = index_dir / "text_metadata.npy"
    faiss_path = index_dir / "text_index.faiss"
    if index_exists(index_dir, "text") and not FORCE:
        print("skip text index")
        return
    if emb_path.exists() and meta_path.exists() and not FORCE:
        emb = np.load(emb_path, allow_pickle=True).astype("float32")
        save_index(emb, faiss_path)
        print("write text faiss", emb.shape[0])
        return
    texts = [x.get("text", "") or "" for x in subtitles]
    if not any(texts):
        raise RuntimeError("No subtitle text to index.")
    emb = encode_texts(model, texts)
    np.save(emb_path, emb)
    np.save(meta_path, np.array(subtitles, dtype=object))
    save_index(emb, faiss_path)
    print("write text index", len(subtitles))

def make_slide_text_index(slides, index_dir, model):
    # Build slide-level text embeddings and index.
    emb_path = index_dir / "slide_text_embeddings.npy"
    meta_path = index_dir / "slide_text_metadata.npy"
    faiss_path = index_dir / "slide_text_index.faiss"
    if index_exists(index_dir, "slide_text") and not FORCE:
        print("skip slide_text index")
        return
    if emb_path.exists() and meta_path.exists() and not FORCE:
        emb = np.load(emb_path, allow_pickle=True).astype("float32")
        save_index(emb, faiss_path)
        print("write slide_text faiss", emb.shape[0])
        return
    kept = [x for x in slides if (x.get("text") or "").strip()]
    if not kept:
        raise RuntimeError("No slide text to index.")
    emb = encode_texts(model, [x["text"] for x in kept])
    np.save(emb_path, emb)
    np.save(meta_path, np.array(kept, dtype=object))
    save_index(emb, faiss_path)
    print("write slide_text index", len(kept))

def image_paths(slides_dir):
    # Collect slide image paths.
    paths = []
    for path in sorted(slides_dir.iterdir()):
        if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
            paths.append(path)
    return paths

def make_image_index(slides_dir, index_dir, model):
    # Build slide image embeddings and index.
    emb_path = index_dir / "image_embeddings.npy"
    meta_path = index_dir / "image_metadata.npy"
    faiss_path = index_dir / "image_index.faiss"
    if index_exists(index_dir, "image") and not FORCE:
        print("skip image index")
        return
    if emb_path.exists() and meta_path.exists() and not FORCE:
        emb = np.load(emb_path, allow_pickle=True).astype("float32")
        save_index(emb, faiss_path)
        print("write image faiss", emb.shape[0])
        return
    paths = image_paths(slides_dir)
    if not paths:
        raise RuntimeError("No slide images found: " + str(slides_dir))
    images = []
    kept = []
    for path in paths:
        try:
            images.append(Image.open(path).convert("RGB"))
            kept.append(str(path))
        except Exception as exc:
            print("skip image", path, exc)
    if not images:
        raise RuntimeError("No readable slide images found: " + str(slides_dir))
    emb = model.encode(images, normalize_embeddings=True, batch_size=BATCH, show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")
    np.save(emb_path, emb)
    np.save(meta_path, np.array(kept, dtype=object))
    save_index(emb, faiss_path)
    print("write image index", len(kept))

def verify_index(index_dir, prefix):
    # Verify that metadata, embeddings, and FAISS counts match.
    emb = np.load(index_dir / (prefix + "_embeddings.npy"), allow_pickle=True)
    meta = np.load(index_dir / (prefix + "_metadata.npy"), allow_pickle=True)
    index = load_index(index_dir / (prefix + "_index.faiss"))
    if emb.shape[0] != len(meta) or index.ntotal != emb.shape[0]:
        raise RuntimeError(prefix + " index count mismatch")
    print("ok", prefix, emb.shape[0])

def verify(video_dir):
    # Verify all required output files.
    index_dir = video_dir / "index"
    for prefix in ["text", "image", "slide_text"]:
        verify_index(index_dir, prefix)
    for path in [video_dir / "slides.json", video_dir / "inter" / "subtitles.json", video_dir / "inter" / "slide_texts.json"]:
        if not path.exists():
            raise FileNotFoundError("Missing: " + str(path))
    print("done", video_dir)

def main():
    # Build all files needed by make_candidates.py from one video and one SRT.
    source = VIDEO_ID or (VIDEO if VIDEO.exists() else SRT)
    vid = video_id(source)
    video_dir = OUT / vid
    index_dir = video_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    slides = make_frames(VIDEO, vid)
    subtitles = make_subtitles(SRT, vid)
    slide_texts = align_slides(slides, subtitles, vid)
    need_text = FORCE or not index_exists(index_dir, "text") or not index_exists(index_dir, "slide_text")
    need_image = FORCE or not index_exists(index_dir, "image")

    if need_text:
        text_model = load_model(TEXT_MODEL)
        make_text_index(subtitles, index_dir, text_model)
        make_slide_text_index(slide_texts, index_dir, text_model)
    if need_image:
        image_model = load_model(IMAGE_MODEL)
        make_image_index(video_dir / "slides_ssim", index_dir, image_model)
    verify(video_dir)

if __name__ == "__main__":
    main()