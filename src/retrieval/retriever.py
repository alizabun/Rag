"""
ADIM 4: Hibrit arama + yeniden sıralama (reranker).

Bir sorgu için bilgi tabanındaki en alakalı 5 belgeyi bulur. Akış:

  sorgu ─┬─ FAISS (anlam)  → en iyi 30 parça ─┐
         └─ BM25  (kelime) → en iyi 30 parça ─┴→ (1) RRF ile birleştir
                                                 (2) belge düzeyine geç                  → 20 aday belge
                                                 (3) reranker ile yeniden puanla
                                                     (+ log dökümü cezası, + ilk aşamayla füzyon) → en iyi 5
                                                 (4) her birine komşu parçaları ekle  → LLM'e gidecek bağlam

Başka dosyalardan kullanımı:
    from retriever import HybridRetriever
    retriever = HybridRetriever()
    results = retriever.search("PacketResponder terminating")
"""
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

# bm25_tokenizer.py, src/indexing klasöründe; onu buradan da kullanabilmek için
sys.path.append(str(Path(__file__).resolve().parent.parent / "indexing"))
from bm25_tokenizer import tokenize  # noqa: E402

INDEX_DIR = Path("indexes")
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-large"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

FIRST_STAGE_K = 30   # FAISS ve BM25'in her birinden alınan parça sayısı
RERANK_K = 20        # reranker'a gönderilen aday belge sayısı
FINAL_K = 5          # sonunda seçilen belge sayısı
RRF_K = 60           # RRF formülündeki sabit (literatürdeki standart değer)

# Testte gördüğümüz iki sorun için iki düzeltme (ikisi de açılıp kapatılabilir):
USE_FUSION = True       # final sıralama = reranker sırası + ilk aşama sırası (RRF ile)
USE_LOG_PENALTY = True  # parçanın çoğu ham log satırıysa reranker puanını düşür
LOG_PENALTY = 0.5       # tamamı log olan parçanın puanı en fazla %50 düşer

# Ham log satırı: zaman damgasıyla başlayan, stack trace ("at x.y(...)") ya da
# "INFO org.apache..." gibi seviye + Java sınıfı içeren satırlar
LOG_LINE = re.compile(
    r"^\s*(\d{2,4}[-/]\d{2}[-/]\d{2}|\d{6} \d{6}|at [\w.$]+\(|\[exec\])"
    r"|\b(INFO|WARN|ERROR|DEBUG|FATAL)\s+\(?[\w$]+\.[\w.$]+"
)


class HybridRetriever:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Arama sistemi yükleniyor ({device.upper()})...")

        # Parçalar: indekslerdeki sıra numarası = bu listedeki sıra
        with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]

        # Her belgenin parçalarını sırayla tut (komşu parçaları bulmak için)
        self.doc_chunks = defaultdict(dict)
        for i, c in enumerate(self.chunks):
            self.doc_chunks[c["metadata"]["doc_id"]][c["metadata"]["chunk_index"]] = i

        self.faiss_index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        with open(INDEX_DIR / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)

        self.embedder = SentenceTransformer(EMBED_MODEL, device=device)
        self.reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=512)
        if device == "cuda":   # fp16: yaklaşık 2 kat hız
            self.embedder.half()
            self.reranker.model.half()

    # ------------------------------------------------------------------
    # İlk aşama: iki ayrı arama
    # ------------------------------------------------------------------
    def search_faiss(self, query, k=FIRST_STAGE_K):
        vector = self.embedder.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True)
        _, ids = self.faiss_index.search(vector.astype("float32"), k)
        return [int(i) for i in ids[0]]

    def search_bm25(self, query, k=FIRST_STAGE_K):
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k]]

    # ------------------------------------------------------------------
    # (1) RRF: iki sıralamayı birleştir
    # ------------------------------------------------------------------
    @staticmethod
    def reciprocal_rank_fusion(rankings, k=RRF_K):
        """Her listede r. sıradaki parçaya 1/(k + r) puan verir ve toplar.
        İki listede de üst sıralarda olan parçalar öne çıkar. Puanların
        ölçeği farklı olsa bile (FAISS 0-1, BM25 0-60) sadece sıralara baktığı için çalışır."""
        scores = defaultdict(float)
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] += 1.0 / (k + rank)
        return sorted(scores, key=scores.get, reverse=True)

    # ------------------------------------------------------------------
    # (2) Belge düzeyine geç: her belgeden en fazla 2 parça
    # ------------------------------------------------------------------
    def candidate_documents(self, chunk_ids, limit=RERANK_K):
        """Sonuçlar tek bir JIRA kaydının parçalarıyla dolmasın diye belge düzeyine geçer.
        Her belge için reranker'a iki parça gönderilir:
          - aramanın bulduğu en iyi parça
          - belgenin İLK parçası (JIRA'da Summary + Description = sorunun tanımı)
        Böylece eşleşen parça bir log dökümü olsa bile, belge açıklamasıyla değerlendirilebilir.
        Dönüş: [(doc_id, [parça numaraları]), ...]  (ilk aşama sırasıyla)"""
        docs = {}
        for i in chunk_ids:
            doc_id = self.chunks[i]["metadata"]["doc_id"]
            if doc_id in docs:
                continue
            if len(docs) == limit:
                break
            first = self.doc_chunks[doc_id].get(0)
            docs[doc_id] = [i] if first in (None, i) else [i, first]
        return list(docs.items())

    # ------------------------------------------------------------------
    # (3) Reranker: sorgu ile her adayı birlikte okuyup puanla
    # ------------------------------------------------------------------
    def rerank_scores(self, query, chunk_ids):
        pairs = [(query, self.chunks[i]["text"]) for i in chunk_ids]
        return np.asarray(self.reranker.predict(pairs, batch_size=16), dtype=float)

    def log_ratio(self, chunk_id):
        """Parçanın satırlarının ne kadarı ham log satırı? (0 = hiç, 1 = tamamı)
        Log dökümleri hatayı AÇIKLAMAZ, sadece tekrarlar; ama sorgudaki satırı birebir
        içerdikleri için reranker onlara yüksek puan verir. Bu oran o etkiyi dengeler."""
        body = self.chunks[chunk_id]["text"].split("\n", 1)[-1]
        lines = [ln for ln in body.splitlines() if ln.strip() and ln.strip() != "```"]
        if not lines:
            return 0.0
        return sum(bool(LOG_LINE.search(ln)) for ln in lines) / len(lines)

    # ------------------------------------------------------------------
    # (4) Komşu parçaları ekle (small-to-big)
    # ------------------------------------------------------------------
    def expand_with_neighbors(self, chunk_id, window=1):
        """Bulunan parçanın bir öncesini ve bir sonrasını da ekler; LLM bağlamı bütün görür."""
        meta = self.chunks[chunk_id]["metadata"]
        siblings = self.doc_chunks[meta["doc_id"]]
        index = meta["chunk_index"]
        parts = []
        for j in range(index - window, index + window + 1):
            if j in siblings:
                text = self.chunks[siblings[j]]["text"]
                parts.append(text.split("\n", 1)[1] if "\n" in text else text)  # başlık satırını tekrarlama
        header = self.chunks[chunk_id]["text"].split("\n", 1)[0]
        return header + "\n" + "\n...\n".join(parts)

    # ------------------------------------------------------------------
    # Hepsi bir arada
    # ------------------------------------------------------------------
    def search(self, query, top_k=FINAL_K, use_fusion=USE_FUSION, use_log_penalty=USE_LOG_PENALTY,
               boost=None):
        """boost: isteğe bağlı bir fonksiyon, boost(parça_no) -> çarpan (ör. 1.2).
        Köprünün filtreleri (kaynak türü, bileşen) bu yolla puan artırıcı olarak uygulanır."""
        # İlk aşama: iki arama + RRF, sonra belge düzeyine geç (20 aday belge)
        fused = self.reciprocal_rank_fusion([self.search_faiss(query), self.search_bm25(query)])
        docs = self.candidate_documents(fused)
        first_stage_order = [doc_id for doc_id, _ in docs]

        # Reranker: her adayın parçalarını puanla (+ istenirse log dökümü cezası)
        all_chunks = [c for _, chunk_list in docs for c in chunk_list]
        scores = dict(zip(all_chunks, self.rerank_scores(query, all_chunks)))
        ratios = {c: self.log_ratio(c) for c in all_chunks}
        if use_log_penalty:
            scores = {c: s * (1 - LOG_PENALTY * ratios[c]) for c, s in scores.items()}
        if boost is not None:
            scores = {c: s * boost(c) for c, s in scores.items()}

        # Her belgenin puanı = en iyi parçasının puanı
        best_chunk = {doc_id: max(chunk_list, key=scores.get) for doc_id, chunk_list in docs}
        rerank_order = sorted(first_stage_order, key=lambda d: scores[best_chunk[d]], reverse=True)

        # Final sıralama: sadece reranker mı, yoksa reranker + ilk aşama birlikte mi?
        if use_fusion:
            final_order = self.reciprocal_rank_fusion([first_stage_order, rerank_order])
        else:
            final_order = rerank_order

        results = []
        for doc_id in final_order[:top_k]:
            chunk_id = best_chunk[doc_id]
            meta = self.chunks[chunk_id]["metadata"]
            results.append({
                "doc_id": doc_id,
                "title": meta["title"],
                "url": meta["url"],
                "source": meta["source"],
                "rerank_score": round(float(scores[chunk_id]), 4),
                "first_stage_rank": first_stage_order.index(doc_id) + 1,
                "log_ratio": round(ratios[chunk_id], 2),
                "matched_chunk_id": self.chunks[chunk_id]["chunk_id"],
                "matched_chunk": self.chunks[chunk_id]["text"],
                "context": self.expand_with_neighbors(chunk_id),
            })
        return results
