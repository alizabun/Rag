"""
Küçük bir ablasyon deneyi: reranker'ın 4 farklı kullanım şeklini yan yana karşılaştırır.

  A) Sadece ilk aşama   : FAISS + BM25 + RRF (reranker yok)
  B) Sadece reranker    : reranker kararını tek başına verir
  C) B + log cezası     : log dökümü parçaların puanı düşürülür
  D) C + füzyon         : reranker sırası ilk aşama sırasıyla RRF ile birleştirilir (varsayılan)

Her sorgu için beklenen doğru kaydın (EXPECTED) her versiyonda kaçıncı sırada çıktığını yazar.
Sonuçlar raporda "hangi teknik ne kadar katkı yaptı" tablosu için kullanılabilir.

Çalıştırma:
  python src/retrieval/compare_rerank.py
"""
from retriever import HybridRetriever

# (sorgu, bu sorgu için doğru olduğunu bildiğimiz JIRA kaydı)
TEST_CASES = [
    ("Exception in receiveBlock for block <*> java.io.IOException: Connection reset by peer",
     "jira-HADOOP-3678"),
    ("Why does a DataNode log Exception in receiveBlock with java.io.IOException "
     "Connection reset by peer, and how is it fixed?",
     "jira-HADOOP-3678"),
    ("BLOCK* NameSystem.addStoredBlock: Redundant addStoredBlock request received for <*> on <*>",
     "jira-HDFS-145"),
    ("datanode stops responding and blocks become under-replicated",
     "jira-HADOOP-5465"),
]

VARIANTS = {
    "A) Sadece ilk aşama": None,
    "B) Sadece reranker": dict(use_fusion=False, use_log_penalty=False),
    "C) Reranker + log cezası": dict(use_fusion=False, use_log_penalty=True),
    "D) C + füzyon (varsayılan)": dict(use_fusion=True, use_log_penalty=True),
}
TOP = 10


def first_stage_docs(retriever, query):
    fused = retriever.reciprocal_rank_fusion([retriever.search_faiss(query), retriever.search_bm25(query)])
    return [doc_id for doc_id, _ in retriever.candidate_documents(fused)][:TOP]


def rank_of(doc_ids, expected):
    return doc_ids.index(expected) + 1 if expected in doc_ids else None


if __name__ == "__main__":
    retriever = HybridRetriever()
    table = {name: [] for name in VARIANTS}

    for query, expected in TEST_CASES:
        print("\n" + "=" * 110)
        print(f"SORGU   : {query}")
        print(f"BEKLENEN: {expected}")
        for name, options in VARIANTS.items():
            if options is None:
                docs = first_stage_docs(retriever, query)
            else:
                docs = [r["doc_id"] for r in retriever.search(query, top_k=TOP, **options)]
            rank = rank_of(docs, expected)
            table[name].append(rank)
            shown = ", ".join(d.replace("jira-", "") for d in docs[:3])
            print(f"  {name:28s} -> doğru kayıt: {'#' + str(rank) if rank else 'ilk 10da yok':12s} | ilk 3: {shown}")

    print("\n" + "=" * 110)
    print("ÖZET (doğru kaydın sırası; küçük = iyi)")
    for name, ranks in table.items():
        in_top1 = sum(r == 1 for r in ranks)
        in_top5 = sum(r is not None and r <= 5 for r in ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        cells = "  ".join(f"#{r}" if r else " -" for r in ranks)
        print(f"  {name:28s} {cells:22s} | 1. sırada: {in_top1}/{len(ranks)}  "
              f"ilk 5te: {in_top5}/{len(ranks)}  MRR: {mrr:.2f}")
