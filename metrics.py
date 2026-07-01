import math

def num(value):
    # Convert a value to float when possible.
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except Exception:
            return None
    return None

def slide_info(item):
    # Read slide metadata fields from one slide record.
    if not isinstance(item, dict):
        return None, None, None, ""
    sid = item.get("slide_id")
    if sid is not None:
        try:
            sid = int(sid)
        except Exception:
            pass
    start = num(item.get("start_time"))
    end = num(item.get("end_time", item.get("endt_time")))
    text = item.get("text", "") or ""
    return sid, start, end, text

def gt_term(slides, term, top_m=3):
    # Build a ground-truth slide set from term matches.
    term = (term or "").lower()
    if not term:
        return set()
    counts = []
    for slide in slides:
        sid, _, _, text = slide_info(slide)
        if sid is None or not text:
            continue
        count = text.lower().count(term)
        if count > 0:
            counts.append((sid, count))
    counts.sort(key=lambda x: x[1], reverse=True)
    result = set()
    for sid, _ in counts[:top_m]:
        result.add(sid)
    return result

def gt_global(slides, top_m=3, min_duration=5.0, include_intro=True):
    # Build a ground-truth slide set from long-duration slides.
    items = []
    for slide in slides:
        sid, start, end, _ = slide_info(slide)
        if sid is None or start is None or end is None:
            continue
        duration = end - start
        if duration >= min_duration:
            items.append((sid, duration))
    items.sort(key=lambda x: x[1], reverse=True)
    result = set()
    for sid, _ in items[:top_m]:
        result.add(sid)
    if include_intro:
        result.add(0)
        result.add(1)
        result.add(2)
    return result