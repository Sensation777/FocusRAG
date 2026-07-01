import math
import re
from pathlib import Path

from keybert import KeyBERT
from sentence_transformers import SentenceTransformer


STOPWORDS = set([
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "with", "and", "or", "that", "this", "it", "we", "you", "they", "as", "at",
    "by", "be", "from", "but", "so", "about", "not", "all", "can", "if", "there",
    "what", "when", "which", "who", "how", "your", "my", "our", "have", "has",
    "had", "do", "does", "did", "will", "would", "should", "may", "might", "must",
])


def get_final_score(item):
    return item["final_score"]


def get_pair_score(row):
    return row[0]


def find_model_path(model_name):
    root = Path.home() / ".cache" / "huggingface" / "hub"
    names = []

    if "/" in model_name:
        names.append("models--" + model_name.replace("/", "--"))
    else:
        names.append("models--sentence-transformers--" + model_name)
        names.append("models--" + model_name)

    for name in names:
        snap_dir = root / name / "snapshots"
        if snap_dir.exists():
            for path in snap_dir.iterdir():
                if path.is_dir():
                    return str(path)

    return model_name


class WindowBasedEmphasisReranker:
    def __init__(self, window_size=2, decay_rate=1.0, tau_w=1.3, stopwords=None, df_min=None):
        self.window_size = window_size
        self.decay_rate = decay_rate
        self.tau_w = tau_w
        self.stopwords = stopwords or STOPWORDS
        self.model_name = "all-MiniLM-L6-v2"
        self.max_phrases = 8
        self.ngram = (1, 3)
        self.top_n = 2

        self.sub_text = {}
        self.sub_ids = []
        self.sub_clean = {}
        self.img_text = {}
        self.img_ids = {}
        self.keybert = None
        self.phrase_cache = {}
        self.score_cache = {}

    def set_sub_text(self, subid2text):
        self.sub_text = subid2text
        self.sub_ids = sorted(subid2text.keys())
        self.sub_clean = {}
        for sid, text in subid2text.items():
            self.sub_clean[sid] = self.clean(text)
        self.score_cache = {}

    def set_img_text(self, imgpath2slidetext):
        self.img_text = imgpath2slidetext

    def set_img_ids(self, imgpath2slideids):
        self.img_ids = imgpath2slideids

    def clean(self, text):
        text = (text or "").lower()
        text = re.sub(r"[^a-z0-9\s]+", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def get_model(self):
        if self.keybert is None:
            path = find_model_path(self.model_name)
            model = SentenceTransformer(path, local_files_only=True)
            self.keybert = KeyBERT(model=model)
        return self.keybert

    def extract_keywords(self, text):
        rows = self.extract_keyphrases(text)
        phrases = []
        for phrase, score in rows:
            phrases.append(phrase)
        return phrases

    def extract_keyphrases(self, text):
        text = (text or "").strip()
        old = self.phrase_cache.get(text)
        if old is not None:
            return old

        model = self.get_model()
        rows = model.extract_keywords(
            text,
            keyphrase_ngram_range=self.ngram,
            stop_words=list(self.stopwords),
            top_n=self.max_phrases,
            use_mmr=False,
        )

        ans = []
        seen = set()
        for phrase, score in rows:
            phrase = self.clean(phrase)
            if phrase and phrase not in seen:
                ans.append((phrase, float(score)))
                seen.add(phrase)

        self.phrase_cache[text] = ans
        return ans

    def has_phrase(self, phrase, text):
        phrase = self.clean(phrase)
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        found = re.search(pattern, text)
        return found is not None

    def decay(self, distance):
        if distance == 0:
            return 1.0
        return math.exp(-distance / self.decay_rate)

    def score_text(self, text, sid):
        sid = int(sid)
        key = (text, sid)
        old = self.score_cache.get(key)
        if old is not None:
            return old

        phrases = self.extract_keyphrases(text)
        center = self.sub_ids.index(sid)
        left = center - self.window_size
        right = center + self.window_size + 1

        if left < 0:
            left = 0
        if right > len(self.sub_ids):
            right = len(self.sub_ids)

        total = 0.0
        weight_total = 0.0

        for phrase, weight in phrases:
            hit = 0.0

            for i in range(left, right):
                cur_sid = self.sub_ids[i]
                cur_text = self.sub_clean[cur_sid]
                if self.has_phrase(phrase, cur_text):
                    distance = abs(i - center)
                    hit = hit + self.decay(distance)

            if hit > 0:
                soft = 1.0 - math.exp(-hit / self.tau_w)
            else:
                soft = 0.0

            total = total + soft * weight
            weight_total = weight_total + weight

        if weight_total == 0.0:
            score = 0.0
        else:
            score = total / weight_total

        self.score_cache[key] = score
        return score

    def score_many_ids(self, text, ids):
        rows = []
        for sid in ids:
            sid = int(sid)
            score = self.score_text(text, sid)
            rows.append((score, sid))

        rows.sort(key=get_pair_score, reverse=True)
        rows = rows[:self.top_n]

        total = 0.0
        top_ids = []
        for score, sid in rows:
            total = total + score
            top_ids.append(sid)

        score = total / float(len(rows))
        best_id = top_ids[0]
        return score, best_id, top_ids

    def get_text_ids(self, item):
        kind = item["modality"]
        data = item["content"]

        if kind == "text":
            if isinstance(data, dict):
                text = data["text"]
                ids = [int(data["subtitle_id"])]
            else:
                text = data[-1]
                ids = [int(data[0])]
            return text, ids

        if kind == "slide_text":
            text = data["text"]
            ids = data["subtitle_ids"]
            return text, ids

        text = self.img_text[data]
        ids = self.img_ids[data]
        return text, ids

    def rerank(self, candidates, alpha=0.8, use_v2=True):
        ans = []

        for item in candidates:
            text, ids = self.get_text_ids(item)
            emp, best_id, top_ids = self.score_many_ids(text, ids)

            sim = float(item["score"])
            item["final_score"] = alpha * sim + (1.0 - alpha) * emp
            item["details"] = {"semantic": sim, "emphasis": emp, "use_v2": use_v2}
            item["details"]["best_subtitle_id"] = best_id
            item["details"]["top_anchor_ids"] = top_ids

            ans.append(item)

        ans.sort(key=get_final_score, reverse=True)
        return ans
