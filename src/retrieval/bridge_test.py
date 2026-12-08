"""
Bulucuyu köprünün gerçek girdileriyle dener.

Çalıştırma:
  python src/retrieval/bridge_test.py                          # 6 okunaklı örnek
  python src/retrieval/bridge_test.py --block blk_6747323096784349069
  python src/retrieval/bridge_test.py --all                    # 160 bloğun hepsi -> results/kanitlar_160.jsonl
"""
import json
import sys
import time
from pathlib import Path

from bridge_retriever import BridgeRetriever

INPUT_FILE = "data/inputs/kopru_girdileri/kopru_ciktilari_160.jsonl"
EXAMPLES_DIR = Path("data/inputs/kopru_girdileri/okunakli_ornekler")
OUTPUT_FILE = Path("results/kanitlar_160.jsonl")


def load_blocks():
    with open(INPUT_FILE, encoding="utf-8") as f:
        return {b["block_id"]: b for b in (json.loads(line) for line in f)}


def show(block, evidence):
    print("\n" + "=" * 110)
    print(f"BLOK: {block['block_id']}   arıza deseni: {block['signature']['failure_patterns'] or '-'}")
    for w in block["warnings"]:
        print(f"  UYARI: {w}")
    print("\n Köprünün soruları:")
    for q in block["queries"]:
        print(f"   [{q['query_id']:13s} ağırlık {q['weight']}] {q['text'][:85]}...")
    print("\n Bulunan kanıtlar (Evidence):")
    for e in evidence:
        print(f"   [{e.source_type:7s} | {e.score:.4f} | {e.query_id:13s}] {e.title[:70]}")
        print(f"      {e.url}")


if __name__ == "__main__":
    blocks = load_blocks()
    retriever = BridgeRetriever()

    if "--all" in sys.argv:
        OUTPUT_FILE.parent.mkdir(exist_ok=True)
        start = time.time()
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            for i, block in enumerate(blocks.values(), 1):
                evidence = retriever.retrieve(block["queries"], k=5)
                f.write(json.dumps({"block_id": block["block_id"],
                                    "evidence": [e.to_dict() for e in evidence]}, ensure_ascii=False) + "\n")
                print(f"\r{i}/{len(blocks)} blok", end="")
        print(f"\n{len(blocks)} blok {time.time() - start:.0f} sn'de tamamlandı -> {OUTPUT_FILE}")

    else:
        if "--block" in sys.argv:
            ids = [sys.argv[sys.argv.index("--block") + 1]]
        else:
            ids = [json.load(open(p, encoding="utf-8"))["block_id"] for p in sorted(EXAMPLES_DIR.glob("*.json"))]
        for block_id in ids:
            start = time.time()
            evidence = retriever.retrieve(blocks[block_id]["queries"], k=5)
            show(blocks[block_id], evidence)
            print(f"\n ({time.time() - start:.1f} sn)")
