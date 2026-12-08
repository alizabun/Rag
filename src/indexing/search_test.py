"""
İndeksleri deneme: örnek sorgularla FAISS ve BM25'in ne bulduğunu yan yana gösterir.

Çalıştırma:
  python src/indexing/search_test.py                       # hazır örnek sorgular
  python src/indexing/search_test.py "kendi sorgun buraya"  # kendi sorgunla

Not: Bu sadece bir kontrol. İki aramayı birleştirme (hibrit arama) ve yeniden
sıralama (reranker) 4. adımda gelecek.
"""
import json
import pickle
import sys

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from bm25_tokenizer import tokenize

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
# bge modeli, SORGUNUN başına bu talimatın eklenmesini bekler (parçalara eklenmez)
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
TOP_K = 5

EXAMPLE_QUERIES = [
    # HDFS_v1 loglarından gerçek şablonlar
    "PacketResponder <*> for block <*> terminating",
    "Exception in receiveBlock for block <*> java.io.IOException: Connection reset by peer",
    "BLOCK* NameSystem.addStoredBlock: Redundant addStoredBlock request received for <*> on <*>",
    # Doğal dilde bir soru
    "datanode stops responding and blocks become under-replicated",
]

# ---------------------------------------------------------------- yükle
print("İndeksler yükleniyor...")
with open("indexes/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
faiss_index = faiss.read_index("indexes/faiss.index")
with open("indexes/bm25.pkl", "rb") as f:
    bm25 = pickle.load(f)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(EMBED_MODEL, device=device)
if device == "cuda":
    model.half()


# ---------------------------------------------------------------- aramalar
def search_faiss(query, k=TOP_K):
    vector = model.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True).astype("float32")
    scores, ids = faiss_index.search(vector, k)
    return list(zip(ids[0], scores[0]))


def search_bm25(query, k=TOP_K):
    scores = bm25.get_scores(tokenize(query))
    best = np.argsort(scores)[::-1][:k]
    return [(i, scores[i]) for i in best]


def show(results):
    for rank, (i, score) in enumerate(results, 1):
        first_line = chunks[i]["text"].split("\n", 1)[0]
        print(f"  {rank}. ({score:.3f}) {first_line[:110]}")


queries = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLE_QUERIES
for q in queries:
    print("\n" + "=" * 100)
    print(f"SORGU: {q}")
    print("\n FAISS (anlamsal):")
    show(search_faiss(q))
    print("\n BM25 (kelime):")
    show(search_bm25(q))
