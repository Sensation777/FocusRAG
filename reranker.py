import re
from collections import Counter


def get_final_score(item):
    return item["final_score"]


class EmphasisReranker:
    def __init__(self, stopwords=None, df_min=None):
        self.stopwords = stopwords or set([
            "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for",
            "with", "and", "or", "that", "this", "it", "we", "you", "they", "as", "at",
            "by", "be", "from", "but", "so", "about", "not", "all", "can", "if", "there",
            "what", "when", "which", "who", "how", "your", "my", "our", "have", "has",
            "had", "do", "does", "did", "will", "would", "should", "may", "might", "must",
        ])
        self.df_min = int(df_min) if df_min is not None else 3
        self.imgpath2slidetext = {}
        self.subid2text = {}
        self.df = {}
        self.stats_ready = False

    def extract_keywords(self, text):
        words = re.findall(r"[a-zA-Z]+", (text or "").lower())
        ans = []
        for word in words:
            if word not in self.stopwords and len(word) > 3:
                ans.append(word)
        return ans

    def set_img_text(self, imgpath2slidetext):
        self.imgpath2slidetext = imgpath2slidetext or {}

    def set_sub_text(self, subid2text):
        self.subid2text = subid2text or {}

    def fit_global_df(self, texts):
        df = Counter()
        for text in texts or []:
            words = set(self.extract_keywords(text))
            if words:
                df.update(words)
        self.df = dict(df)
        self.stats_ready = True

    def prep_stats(self, candidates):
        if self.subid2text:
            texts = list(self.subid2text.values())
        else:
            texts = []
            for item in candidates or []:
                text = self.get_text(item)
                if text:
                    texts.append(text)
        self.fit_global_df(texts)

    def compute_emphasis_score(self, text):
        if not self.stats_ready:
            self.fit_global_df([])

        words = set(self.extract_keywords(text))
        if not words:
            return 0.0

        hit = 0
        for word in words:
            count = self.df.get(word, 0)
            if count >= self.df_min:
                hit = hit + 1

        return hit / float(len(words))

    def score_slide(self, slide):
        if not isinstance(slide, dict):
            score = 0.0
            best_id = None
            return score, best_id

        ids = slide.get("subtitle_ids")
        if isinstance(ids, list) and ids and self.subid2text:
            best_score = 0.0
            best_id = None
            for sid in ids:
                try:
                    sid = int(sid)
                except Exception:
                    continue
                score = self.compute_emphasis_score(self.subid2text.get(sid, ""))
                if score > best_score:
                    best_score = score
                    best_id = sid
            return best_score, best_id

        text = slide.get("text", "") or ""
        score = self.compute_emphasis_score(text)
        best_id = None
        return score, best_id

    def get_text(self, item):
        kind = item.get("modality")
        data = item.get("content")

        if kind == "text":
            if isinstance(data, (list, tuple)) and data:
                text = data[-1]
                if text is None:
                    text = ""
                return text
            if isinstance(data, dict):
                text = data.get("text", "")
                if text is None:
                    text = ""
                return text

        if kind == "slide_text" and isinstance(data, dict):
            text = data.get("text", "")
            if text is None:
                text = ""
            return text

        if kind == "image" and isinstance(data, str):
            text = self.imgpath2slidetext.get(data, "")
            if text is None:
                text = ""
            return text

        return ""

    def rerank(self, candidates, alpha=0.8):
        ans = []
        self.prep_stats(candidates)

        for item in candidates:
            try:
                sim = float(item.get("score", 0.0))
            except Exception:
                sim = 0.0

            kind = item.get("modality")
            data = item.get("content")
            best_id = None

            if kind == "slide_text" and isinstance(data, dict):
                emp, best_id = self.score_slide(data)
            else:
                text = self.get_text(item)
                emp = self.compute_emphasis_score(text)

            item["final_score"] = alpha * sim + (1 - alpha) * emp
            item["details"] = {"semantic": sim, "emphasis": emp}
            if best_id is not None:
                item["details"]["best_subtitle_id"] = best_id

            ans.append(item)

        ans.sort(key=get_final_score, reverse=True)
        return ans
