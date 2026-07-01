# FocusRAG
FocusRAG support lecture video retrieval that consider both semantic similarity and emphasis extent.

It builds retrieval candidates from subtitle text, slide images, and slide
text. 

## Files

```text
build_indexes.py       build slides, subtitles, embeddings, and FAISS index files
make_queries.py        create query files for each video
make_candidates.py     create candidates for each query
r1_make_data.py        turn candidates into train/val/test CSV files
r1_train.py            train and evaluate the R1 learned reranker
reranker.py            V1 emphasis score
reranker_v2.py         V2 local-window emphasis score
metrics.py             create ground-truth slide ids
ranking_metrics.py     compute Recall@K and nDCG@K
```

## Data 
For one video, the processed folder looks like this:

```text
outputs/{video_id}/
  slides.json
  slides_ssim/
  inter/
    subtitles.json
    slide_texts.json
  index/
    text_metadata.npy
    text_embeddings.npy
    text_index.faiss
    image_metadata.npy
    image_embeddings.npy
    image_index.faiss
    slide_text_metadata.npy
    slide_text_embeddings.npy
    slide_text_index.faiss
  eval/
    queries.json
    candidates.jsonl
```

Global queries are shared by all videos:

```text
outputs/eval/global_queries.json
```

## Run Order
Run scripts from the project root.
```text
1. build_indexes.py
2. make_queries.py
3. make_candidates.py
4. r1_make_data.py
5. r1_train.py
```

`make_candidates.py` skips videos that already have, so if one video failed, rerun `make_candidates.py`; it will only create missing
candidate files.