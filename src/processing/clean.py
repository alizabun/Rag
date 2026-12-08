"""
ADIM 2a: Ham veriyi TEMİZLER ve FİLTRELER (parçalama yapmaz).

Girdi : data/raw/hadoop_docs.jsonl, data/raw/stackoverflow.jsonl, data/raw/jira.jsonl
Çıktı : data/processed/documents.jsonl   -> temizlenmiş belgeler (1 satır = 1 belge)
        data/processed/clean_stats.json  -> neyin neden atıldığının özeti

Çalıştırma (proje klasörünün içinden):
  python src/processing/clean.py

Ne yapar?
  - JIRA: test çıktısı / "+1 looks good" gibi bilgi taşımayan yorumları, birim testi
    kayıtlarını ve HDFS ile ilgisi olmayan eski HADOOP kayıtlarını atar.
  - Tüm kaynaklar: okunamayan (binary) satırları siler, çok uzun log bloklarını kısaltır.
  - Dokümanlar: sayfa başındaki içindekiler listesini ve tekrar eden ayarları atar.
Parçalama bir sonraki dosyada: chunk.py
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- ayarlar
MAX_CODE_BLOCK = 1500    # çok uzun log/stack trace bloklarını kısalt
MAX_JIRA_CHARS = 20000   # tek bir JIRA kaydının en fazla uzunluğu (temizlik sonrası)
LEGACY_YEAR = 2010       # bundan önceki kayıtlar "eski dönem" (HDFS_v1 logları 2008)

# HDFS ile ilgili olduğunu gösteren kelimeler (eski HADOOP kayıtlarını süzmek için)
HDFS_TERMS = re.compile(
    r"\b(dfs|hdfs|datanode|namenode|data ?node|name ?node|block|replica\w*|fsck|safe ?mode|"
    r"lease|edit ?log|fsimage|checkpoint|dfsclient|fsnamesystem|heartbeat|decommission)",
    re.IGNORECASE,
)

# İnsanların elle yapıştırdığı test-patch / CI çıktıları (bilgi taşımaz)
QA_LINE = re.compile(
    r"^\s*(\[exec\]|\|\s*[+-][01]|[+-][01]\s+(overall|@author|tests included|javadoc|javac|"
    r"findbugs|release audit|core tests|contrib tests|checkstyle|whitespace|mvninstall|compile|"
    r"unit|asflicense|test4tests|eclipse|shadedclient|mvnsite|system test framework)|"
    r".*Integrated in .*(Hadoop|Jenkins|Hudson)|.*(SUCCESS|FAILURE): Integrated in)",
    re.IGNORECASE,
)

# Bunlarla başlayan / sadece "test" bileşenli JIRA kayıtları birim testi hatasıdır,
# gerçek bir kümedeki arızayla ilgisi yoktur (ör. "TestDFSUpgrade fails once in a while")
TEST_ISSUE = re.compile(r"^(Test\w+|TestCase)")

# ---------------------------------------------------------------- yardımcılar
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def year_of(date_str):
    return int(date_str[:4]) if date_str and date_str[:4].isdigit() else None


def is_garbage_line(line):
    """İkili (binary) dosya içeriği gibi okunamayan satırları yakalar."""
    if "�" in line and line.count("�") >= 2:
        return True
    if len(line) < 20:
        return False
    weird = sum(1 for ch in line if not (ch.isprintable() or ch == "\t"))
    weird += sum(1 for ch in line if 0x80 <= ord(ch) <= 0x9F)
    return weird / len(line) > 0.15


def shorten_code_blocks(text):
    """Çok uzun kod/log bloklarının başını (en bilgilendirici kısım) ve sonunu tutar."""
    def repl(m):
        body = m.group(1)
        if len(body) <= MAX_CODE_BLOCK:
            return m.group(0)
        return f"```\n{body[:1200]}\n... [kısaltıldı] ...\n{body[-300:]}\n```"
    return re.sub(r"```\n(.*?)\n```", repl, text, flags=re.DOTALL)


def clean_text(text):
    lines = [ln for ln in text.splitlines() if not is_garbage_line(ln)]
    text = "\n".join(lines)
    text = shorten_code_blocks(text)
    text = re.sub(r"```\s*```", "", text)            # boş kod blokları
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_comment(body):
    lines = [ln for ln in body.splitlines() if not QA_LINE.search(ln)]
    body = clean_text("\n".join(lines))
    # Sadece "result of test-patch" gibi bir başlık kaldıysa yorumu tamamen at
    if len(re.sub(r"[`\s]", "", body)) < 30:
        return ""
    return body


# ---------------------------------------------------------------- kaynaklar
def process_docs(rows, stats):
    docs, seen = [], set()
    for r in rows:
        if r["id"] in seen:
            stats["docs_tekrar_atildi"] += 1
            continue
        seen.add(r["id"])
        meta = r["metadata"]
        if meta.get("doc_type") == "config":
            # Açıklaması olmayan ayarlar bilgi taşımaz
            if len(r["text"]) < 90:
                stats["docs_aciklamasiz_ayar_atildi"] += 1
                continue
            text = r["text"]
        else:
            text = remove_toc(r["text"])
        docs.append({**r, "text": clean_text(text), "metadata": {**meta, "era": "modern"}})
    return docs


def remove_toc(text):
    """Sayfa başındaki içindekiler listesini atar (# Başlık'tan sonra gelen '- ...' satırları)."""
    lines = text.splitlines()
    out, in_toc = [], False
    for ln in lines:
        if ln.startswith("# "):
            out.append(ln)
            in_toc = True
            continue
        if in_toc and (ln.startswith("- ") or not ln.strip()):
            continue
        in_toc = False
        out.append(ln)
    return "\n".join(out)


def process_stackoverflow(rows, stats):
    docs = []
    for r in rows:
        text = clean_text(r["text"])
        if len(text) < 150:
            stats["so_kisa_atildi"] += 1
            continue
        y = year_of(r["metadata"].get("created"))
        docs.append({**r, "text": text,
                     "metadata": {**r["metadata"], "year": y,
                                  "era": "legacy" if y and y < LEGACY_YEAR else "modern"}})
    return docs


def process_jira(rows, stats):
    docs = []
    for r in rows:
        meta = r["metadata"]
        if meta.get("issue_type") == "Test":
            stats["jira_test_kaydi_atildi"] += 1
            continue
        summary = r["title"].split("] ", 1)[-1].strip()
        if TEST_ISSUE.match(summary) or meta.get("components") == ["test"]:
            stats["jira_birim_testi_kaydi_atildi"] += 1
            continue
        description = clean_text(r.get("description") or "")
        if meta["project"] == "HADOOP-dfs" and not HDFS_TERMS.search(r["title"] + " " + description):
            stats["jira_hdfs_disi_eski_kayit_atildi"] += 1
            continue

        comments = []
        for c in r.get("comments", []):
            body = clean_comment(c["body"])
            if body:
                comments.append(f"- {c['author']}: {body}")
            else:
                stats["jira_test_ciktisi_yorum_atildi"] += 1

        parts = [f"Summary: {summary}"]
        if description:
            parts.append(f"Description:\n{description}")
        if comments:
            parts.append("Comments:\n" + "\n\n".join(comments))
        text = "\n\n".join(parts)
        if len(text) < 150:
            stats["jira_bos_kayit_atildi"] += 1
            continue
        if len(text) > MAX_JIRA_CHARS:
            text = text[:MAX_JIRA_CHARS]
            stats["jira_kirpilan_uzun_kayit"] += 1

        y = year_of(meta.get("created"))
        docs.append({
            "id": r["id"], "source": "jira", "url": r["url"], "title": r["title"], "text": text,
            "metadata": {**meta, "year": y, "era": "legacy" if y and y < LEGACY_YEAR else "modern"},
        })
    return docs


# ---------------------------------------------------------------- ana akış
def main():
    parser = argparse.ArgumentParser(description="Ham veriyi temizler ve filtreler")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()
    raw, out = Path(args.raw_dir), Path(args.out_dir)

    stats = Counter()
    docs = []
    docs += process_docs(read_jsonl(raw / "hadoop_docs.jsonl"), stats)
    docs += process_stackoverflow(read_jsonl(raw / "stackoverflow.jsonl"), stats)
    docs += process_jira(read_jsonl(raw / "jira.jsonl"), stats)
    write_jsonl(out / "documents.jsonl", docs)

    summary = {"belge_sayisi": dict(Counter(d["source"] for d in docs)), "atilanlar": dict(stats)}
    (out / "clean_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"{len(docs)} temiz belge -> {out / 'documents.jsonl'}")


if __name__ == "__main__":
    main()
