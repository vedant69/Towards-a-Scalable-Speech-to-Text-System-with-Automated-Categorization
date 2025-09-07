# pip install pymongo
# pip install bertopic
# pip install hdbscan
# pip install umap-learn
# pip install nltk
# pip install sentence-transformers

from pymongo import MongoClient
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sentence_transformers import SentenceTransformer
from IPython.display import display, HTML
from IPython.display import display
import umap, hdbscan, nltk, re, pandas as pd
from collections import defaultdict

nltk.download("stopwords")
STOP = set(nltk.corpus.stopwords.words("english"))
STOP.update(["see","previous","question","answer"])   # domain extras

NGROK_HOST = "4.tcp.eu.ngrok.io"    # ⇦ edit
NGROK_PORT = 12632                  # ⇦ edit
client = MongoClient(f"mongodb://{NGROK_HOST}:{NGROK_PORT}/")
col = client["transcript"]["transcripts_timestamp"]
print("✅ MongoDB connected • docs in collection:", col.count_documents({}))

WINDOW = 10.0       # seconds per chunk
MAX_VIDEOS = 50     # limit for demo – raise or remove later

def clean(t):
    t = re.sub(r"[^a-zA-Z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP)

def seg(words, win=30.0):
    buckets = defaultdict(list)
    for w in words:
        buckets[int(w["start_time"]//win)*win].append(w["word"])
    return buckets
meta, docs = [], []

for doc in col.find().limit(MAX_VIDEOS):
    fname, words = doc["filename"], doc["timestamped_transcript"]
    for start, toks in seg(words, WINDOW).items():
        end  = start + WINDOW
        raw  = " ".join(toks)
        docs.append(clean(raw))
        meta.append({"filename": fname, "start": start, "end": end, "text": raw})

print(f"✅ {len(docs)} segments from {MAX_VIDEOS} videos (window={WINDOW}s)")

# --- 1. Embeddings
emb_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- 2. UMAP
umap_model = umap.UMAP(
    n_neighbors=15, n_components=5, min_dist=0.0,
    metric="cosine", random_state=42,
)

# --- 3. Adaptive HDBSCAN
def make_hdbscan(n_docs, pct=0.01, floor=3, ceil=100):
    mcs = max(floor, min(int(n_docs*pct), ceil))
    print("min_cluster_size set to:", mcs)
    return hdbscan.HDBSCAN(
        min_cluster_size=mcs,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

hdbscan_model = make_hdbscan(len(docs))

# --- 4. Vectorizer + representation
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer(stop_words=list(STOP), ngram_range=(1,3), min_df=1)
rep_model = KeyBERTInspired()

# --- 5. Assemble BERTopic
topic_model = BERTopic(
    embedding_model=emb_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer,
    representation_model=rep_model,
    verbose=True,
    calculate_probabilities=False,
)

topics, _ = topic_model.fit_transform(docs)
info = topic_model.get_topic_info()
n_real = len(info[info.Topic >= 0])

if n_real <= 1:
    print("⚠️ Only one cluster detected ➜ lowering min_cluster_size and retrying…")
    hdbscan_model = make_hdbscan(len(docs), pct=0.01, floor=2)
    topic_model.hdbscan_model = hdbscan_model
    topics, _ = topic_model.fit_transform(docs)
    info = topic_model.get_topic_info()
    n_real = len(info[info.Topic >= 0])
    if n_real <= 1:
        raise RuntimeError("Still only one topic. Add more data or lower min_cluster_size further.")

print("✅ Finished – real topics found:", n_real)

topic_names = info.set_index("Topic")["Name"].to_dict()

df = pd.DataFrame(meta)
df["topic"]       = topics
df["topic_label"] = df["topic"].map(topic_names)
df.head()

# ── Display and export every topic label for every transcript ───────────

# 1️⃣  Full table: every 30-sec segment with its topic label
display(HTML("<h3>All segments with topic labels</h3>"))
display(df[["filename", "start", "end", "topic", "topic_label", "text"]])

# 2️⃣  Unique topic-ID → label mapping
topic_names_df = (
    df[["topic", "topic_label"]]
    .drop_duplicates()
    .sort_values("topic")
    .reset_index(drop=True)
)
display(HTML("<h3>Topic ID → Label map</h3>"))
display(topic_names_df)

# 3️⃣  How many segments per topic across ALL videos
topic_freq = df["topic_label"].value_counts().reset_index(name="segments")
topic_freq.columns = ["topic_label", "segments"]
display(HTML("<h3>Segment count per topic (all videos)</h3>"))
display(topic_freq)

# 4️⃣  (Optional) per-video pivot table
pivot = (
    df.groupby(["filename", "topic_label"])
      .size()
      .unstack(fill_value=0)
)
display(HTML("<h3>Segment count per topic per video</h3>"))
display(pivot)

# 5️⃣  Save everything to CSV for external use
df.to_csv("all_segments_with_topics.csv", index=False)
topic_names_df.to_csv("topic_id_to_label.csv", index=False)
pivot.to_csv("topic_counts_per_video.csv")
print("📄 Saved: all_segments_with_topics.csv, topic_id_to_label.csv, topic_counts_per_video.csv")

for vid in df.filename.unique():
    print(f"\n=== {vid} ===")
    for _, r in df[df.filename==vid].sort_values("start").iterrows():
        print(f"{r.start:>6.1f}–{r.end:>6.1f}s → {r.topic_label}")


if n_real >= 2:
    display(topic_model.visualize_barchart(top_n_topics=min(16, n_real)))
else:
    print("Not enough clusters for a barchart.")


# to save in csv
# ================================================
# Topic frequencies for *every* video in the corpus
# ================================================

import pandas as pd

# ── OPTION A — use the DataFrame we already built ──────────────────────
# df must contain: filename • topic • topic_label
all_counts_df = (
    df[df["topic"] != -1]                          # drop noise cluster
      .groupby(["filename", "topic", "topic_label"])
      .size()
      .reset_index(name="segments")
      .sort_values(["filename", "segments"], ascending=[True, False])
)

print("📊  Topic frequency per video (from df)")
display(all_counts_df.head(20))   # show first 20 rows; remove .head() to see all

# Pivot version: rows = filename, cols = topic_label  (0 = none)
pivot_table = (
    all_counts_df
      .pivot_table(index="filename",
                   columns="topic_label",
                   values="segments",
                   fill_value=0)
)
print("\nPivot table:")
display(pivot_table.head())       # one row per transcript

# ── OPTION B — use BERTopic's built-in helper  (same result, different route) ──
# 1. Build the 'classes' list in the same order as `docs`
classes = [m["filename"] for m in meta]    # meta came from segmentation loop

# 2. Compute counts
topics_per_cls = topic_model.topics_per_class(docs=docs, classes=classes)
topics_per_cls = topics_per_cls[topics_per_cls["Topic"] != -1]   # drop noise

print("\n📊  Topic frequency per video (topics_per_class helper)")
display(topics_per_cls.head(20))

# ── OPTIONAL: save to CSVs for downstream analysis ─────────────────────
all_counts_df.to_csv("topic_frequencies_per_video.csv", index=False)
pivot_table.to_csv("topic_pivot_per_video.csv")
print("\n✅ CSVs saved: topic_frequencies_per_video.csv  |  topic_pivot_per_video.csv")
