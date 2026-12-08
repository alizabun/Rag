"""
ADIM 3: Parçalardan iki arama indeksi kurar ve diske kaydeder.

Girdi : data/processed/chunks.jsonl
Çıktı : indexes/faiss.index    -> anlamsal arama (vektörler)
        indexes/bm25.pkl       -> kelime araması
        indexes/chunks.jsonl   -> parçaların kopyası (sıra numarası = indeksteki yeri)

Çalıştırma:
  python src/indexing/build_index.py

Kullanılan hazır kütüphaneler:
  - sentence-transformers : bge-large modelini ekran kartında çalıştırıp metni vektöre çevirir
  - faiss                 : vektörleri saklar ve en yakınlarını çok hızlı bulur (Meta)
  - rank_bm25             : klasik BM25 kelime araması
"""
import json
import pickle
import shutil
import time
from pathlib import Path

import faiss
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from bm25_tokenizer import tokenize

CHUNKS_FILE = "data/processed/chunks.jsonl"
INDEX_DIR = Path("indexes")

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 64          # ekran kartına tek seferde gönderilen parça sayısı


# ------------------------------------------------------------------
# 1) Parçaları oku
# ------------------------------------------------------------------
def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ------------------------------------------------------------------
# 2) FAISS: parçaları vektöre çevir ve indeksle
# ------------------------------------------------------------------
def build_faiss(texts):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding modeli yükleniyor ({EMBED_MODEL}) -> {device.upper()}")
    if device == "cpu":
        print("UYARI: Ekran kartı bulunamadı, CPU'da çalışacak (çok yavaş olabilir).")

    model = SentenceTransformer(EMBED_MODEL, device=device)
    if device == "cuda":
        model.half()   # fp16: yaklaşık 2 kat hız, kalite kaybı pratikte yok

    # normalize_embeddings=True -> her vektörün uzunluğu 1 olur.
    # Böylece iki vektörün iç çarpımı (inner product) = kosinüs benzerliği.
    # NOT: Parçalara talimat eklenmez; "Represent this sentence..." talimatı
    #      sadece arama yaparken SORGUYA eklenir (bkz. search_test.py).
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")

    # IndexFlatIP: tüm vektörlerle tek tek iç çarpım hesaplar -> kesin sonuç.
    # 44 bin vektörde bu zaten milisaniyeler sürer; daha karmaşık yapıya gerek yok.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


# ------------------------------------------------------------------
# 3) BM25: parçaları kelimelere ayır ve indeksle
# ------------------------------------------------------------------
def build_bm25(texts):
    tokenized = [tokenize(t) for t in tqdm(texts, desc="BM25 için kelimelere ayırma")]
    return BM25Okapi(tokenized)


# ------------------------------------------------------------------
# 4) Hepsini çalıştır ve kaydet
# ------------------------------------------------------------------
if __name__ == "__main__":
    INDEX_DIR.mkdir(exist_ok=True)
    chunks = load_chunks(CHUNKS_FILE)
    texts = [c["text"] for c in chunks]
    print(f"{len(chunks)} parça okundu.\n")

    start = time.time()
    faiss_index = build_faiss(texts)
    faiss.write_index(faiss_index, str(INDEX_DIR / "faiss.index"))
    print(f"FAISS hazır: {faiss_index.ntotal} vektör ({(time.time() - start) / 60:.1f} dk)\n")

    start = time.time()
    bm25 = build_bm25(texts)
    with open(INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 hazır ({(time.time() - start) / 60:.1f} dk)\n")

    # İndekslerdeki 5. vektör = bu dosyadaki 5. satır. Aramada sonucu metne çevirmek için.
    shutil.copy(CHUNKS_FILE, INDEX_DIR / "chunks.jsonl")
    print(f"Tamamlandı. Dosyalar: {INDEX_DIR.resolve()}")
