"""
4. adımı deneme: her sorgu için reranker'dan ÖNCEKİ ve SONRAKİ sıralamayı gösterir.

Çalıştırma:
  python src/retrieval/retrieval_test.py
  python src/retrieval/retrieval_test.py "kendi sorgun"
  python src/retrieval/retrieval_test.py --context "kendi sorgun"   # LLM'e gidecek metni de göster
"""
import sys
import time

from retriever import HybridRetriever

EXAMPLE_QUERIES = [
    "PacketResponder <*> for block <*> terminating",
    "Exception in receiveBlock for block <*> java.io.IOException: Connection reset by peer",
    "BLOCK* NameSystem.addStoredBlock: Redundant addStoredBlock request received for <*> on <*>",
    "datanode stops responding and blocks become under-replicated",
]


def title_of(retriever, doc_id):
    first_chunk = retriever.doc_chunks[doc_id][min(retriever.doc_chunks[doc_id])]
    return retriever.chunks[first_chunk]["text"].split("\n", 1)[0][:100]


def show_stages(retriever, query, show_context):
    print("\n" + "=" * 110)
    print(f"SORGU: {query}")

    fused = retriever.reciprocal_rank_fusion([retriever.search_faiss(query), retriever.search_bm25(query)])
    docs = retriever.candidate_documents(fused)
    print("\n [Aşama 1] FAISS + BM25 + RRF sonrası ilk 5 belge (reranker'dan ÖNCE):")
    for rank, (doc_id, _) in enumerate(docs[:5], 1):
        print(f"   {rank}. {title_of(retriever, doc_id)}")

    start = time.time()
    results = retriever.search(query)
    print(f"\n [Aşama 2] FİNAL SONUÇ ({time.time() - start:.1f} sn)"
          f"   [puan | ilk aşamadaki sırası | log oranı]")
    for rank, r in enumerate(results, 1):
        print(f"   {rank}. [{r['rerank_score']:.3f} | #{r['first_stage_rank']} | {r['log_ratio']:.1f}] "
              f"{title_of(retriever, r['doc_id'])}")

    if show_context:
        print("\n [LLM'e gidecek bağlam - 1. sonuç]:")
        print(results[0]["context"][:2500])


if __name__ == "__main__":
    args = sys.argv[1:]
    show_context = "--context" in args
    args = [a for a in args if a != "--context"]
    queries = [" ".join(args)] if args else EXAMPLE_QUERIES

    retriever = HybridRetriever()
    for q in queries:
        show_stages(retriever, q, show_context)
