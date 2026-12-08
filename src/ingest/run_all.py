"""
Üç kaynaktan TÜM veriyi sırayla indirir.

Çalıştırma (proje klasörünün içinden):
  python src/ingest/run_all.py --test   # önce deneme (1-2 dakika)
  python src/ingest/run_all.py          # tam indirme

Eski deneme dosyalarını silmene gerek yok, üzerlerine yazılır.
Toplam süre: yaklaşık 1-1,5 saat (en uzunu JIRA). Bilgisayar uyku moduna girmesin.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
STEPS = [
    ("Hadoop dokümanları", "hadoop_docs.py", "data/raw/hadoop_docs.jsonl"),
    ("Stack Overflow", "stackoverflow.py", "data/raw/stackoverflow.jsonl"),
    ("JIRA", "jira.py", "data/raw/jira.jsonl"),
]


def count_lines(path):
    p = Path(path)
    return sum(1 for _ in p.open(encoding="utf-8")) if p.exists() else 0


# --test ile çalıştırınca her kaynaktan sadece birkaç kayıt çekilir (1-2 dakika)
TEST_ARGS = {
    "hadoop_docs.py": ["--max-pages", "3"],
    "stackoverflow.py": ["--max-pages", "1"],
    "jira.py": ["--limit", "20"],
}


def main():
    test_mode = "--test" in sys.argv
    if test_mode:
        print("DENEME MODU: her kaynaktan az sayıda kayıt çekilecek")
    summary = []
    for name, script, out in STEPS:
        print(f"\n===== {name} indiriliyor =====")
        start = time.time()
        extra = TEST_ARGS[script] if test_mode else []
        result = subprocess.run([sys.executable, str(HERE / script), *extra])
        minutes = (time.time() - start) / 60
        status = "TAMAM" if result.returncode == 0 else "HATA"
        summary.append((name, status, count_lines(out), minutes))

    print("\n===== ÖZET =====")
    for name, status, n, minutes in summary:
        print(f"{name:20s} {status:6s} {n:6d} kayıt   {minutes:5.1f} dk")

    # JIRA'da kaynaklara göre dağılım (eski HADOOP kayıtları geldi mi?)
    jira = Path("data/raw/jira.jsonl")
    if jira.exists():
        counts = {}
        for line in jira.open(encoding="utf-8"):
            p = json.loads(line)["metadata"]["project"]
            counts[p] = counts.get(p, 0) + 1
        print("JIRA dağılımı:", counts)


if __name__ == "__main__":
    main()
