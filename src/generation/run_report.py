"""
UÇTAN UCA: köprü girdisi -> Bulucu -> Raporcu (Gemini) -> Doğrulayıcı -> rapor.

Çalıştırma:
  python src/generation/run_report.py                                   # 1. okunaklı örnek
  python src/generation/run_report.py --block blk_6747323096784349069
  python src/generation/run_report.py --examples                        # 6 okunaklı örneğin hepsi
Raporlar results/raporlar/<blok>.json dosyasına da kaydedilir.
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "retrieval"))
from bridge_retriever import BridgeRetriever  # noqa: E402
from reporter import Reporter  # noqa: E402
from verifier import Verifier  # noqa: E402

INPUT_FILE = "data/inputs/kopru_girdileri/kopru_ciktilari_160.jsonl"
EXAMPLES_DIR = Path("data/inputs/kopru_girdileri/okunakli_ornekler")
OUT_DIR = Path("results/raporlar")

STATUS_ICON = {"dogrulandi": "✔", "kismen": "~", "dogrulanamadi": "✘", "kaynaksiz": "?"}
SAFETY_LABEL = {"salt_okunur": "GÜVENLİ", "dikkat": "DİKKAT", "tehlikeli": "TEHLİKELİ"}


def print_report(r):
    print("\n" + "=" * 100)
    print(f"RAPOR: {r.block_id}      güven: {r.confidence.upper()}")
    for w in r.warnings:
        print(f"  ! {w}")
    print(f"\nNE OLDU?\n  {r.summary}")
    print(f"\nNEDEN OLDU?\n  {r.suspected_cause}")
    print("\nNASIL ÇÖZÜLÜR?")
    for i, step in enumerate(r.steps, 1):
        print(f"  {i}. {step}")
    if r.commands:
        print("\nKOMUTLAR:")
        for c in r.commands:
            where = "kaynakta var" if c.in_sources else "kaynakta YOK"
            syntax = "" if c.syntax_ok else "; YAZIMI HATALI"
            print(f"  [{SAFETY_LABEL[c.safety]:9s}] {c.command}   ({c.purpose}; {where}{syntax})")
    print("\nCÜMLE CÜMLE DOĞRULAMA:")
    names = {"ne_oldu": "Ne oldu", "neden": "Neden", "cozum": "Çözüm"}
    for c in r.claims:
        copy = "  (KOPYA)" if c.copied else ""
        print(f"  {STATUS_ICON[c.status]} [{names[c.section]:8s} {c.status} {c.match_score:.2f}] {c.text}  {c.evidence_ids}{copy}")
    print("\nKAYNAKLAR:")
    for key, e in r.evidence_map.items():
        if key != "A":
            print(f"  {key}: {e['title'][:70]}  {e['url']}")
    print("  A : anomali açıklamasının kendisi (köprü girdisi)")


def load_blocks():
    with open(INPUT_FILE, encoding="utf-8") as f:
        return {b["block_id"]: b for b in (json.loads(line) for line in f)}


if __name__ == "__main__":
    blocks = load_blocks()
    example_ids = [json.load(open(p, encoding="utf-8"))["block_id"] for p in sorted(EXAMPLES_DIR.glob("*.json"))]
    if "--block" in sys.argv:
        ids = [sys.argv[sys.argv.index("--block") + 1]]
    elif "--examples" in sys.argv:
        ids = example_ids
    else:
        ids = example_ids[:1]

    retriever, reporter, verifier = BridgeRetriever(), Reporter(), Verifier()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for n, block_id in enumerate(ids, 1):
        print(f"\n>>> Blok {n}/{len(ids)}: {block_id} işleniyor...")
        block = blocks[block_id]
        evidence = retriever.retrieve(block["queries"], k=5)      # Bulucu
        try:
            report = reporter.generate(block, evidence)          # Raporcu
        except RuntimeError as e:                                # hiçbir model cevap vermediyse
            print(f"  ATLANDI: {e}")                             # bu bloğu geç, diğerlerine devam et
            continue
        report = verifier.verify(report, evidence)               # Doğrulayıcı
        print_report(report)
        (OUT_DIR / f"{block_id}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nRaporlar kaydedildi: {OUT_DIR.resolve()}")
