"""
Apache JIRA'dan çözülmüş (Fixed) HDFS hata kayıtlarını indirir.

İki kaynaktan çeker:
  - HDFS projesi        -> 2009'dan sonraki HDFS hataları
  - HADOOP projesi, "dfs" bileşeni -> 2009 öncesi HDFS hataları
    (HDFS_v1 logları 2008 dönemine ait, bu yüzden bu kısım çok değerli)

Çalıştırma:
  python src/ingest/jira.py               # hepsini indir (~1 saat sürebilir)
  python src/ingest/jira.py --limit 100   # önce az sayıda deneyip çıktıya bak

Çıktı:
  data/raw/jira.jsonl   (her satır = bir JIRA kaydı)
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

SEARCH_URL = "https://issues.apache.org/jira/rest/api/2/search"
BROWSE_URL = "https://issues.apache.org/jira/browse/"

# Her kaynak için sırayla denenecek sorgular: ilki hata verirse ikincisine geçilir
QUERIES = {
    "HDFS": [
        "project = HDFS AND resolution = Fixed ORDER BY key ASC",
    ],
    "HADOOP-dfs": [
        "project = HADOOP AND component = dfs AND resolution = Fixed ORDER BY key ASC",
        # Yedek: "dfs" bileşeni bulunamazsa 2009 öncesi HDFS ile ilgili kayıtları metinden bul
        'project = HADOOP AND resolution = Fixed AND created < "2009-07-01" AND '
        '(text ~ "datanode" OR text ~ "namenode" OR text ~ "dfs" OR text ~ "block") ORDER BY key ASC',
        # Son çare: 2009 öncesi tüm çözülmüş HADOOP kayıtları (HDFS dışı olanları sonra filtreleriz)
        'project = HADOOP AND resolution = Fixed AND created < "2009-07-01" ORDER BY key ASC',
    ],
}

FIELDS = [
    "summary", "description", "comment", "created", "resolutiondate",
    "versions", "fixVersions", "components", "issuetype", "priority",
]

PAGE_SIZE = 50          # tek istekte gelen kayıt sayısı
SLEEP_SECONDS = 1.0     # sunucuyu yormamak için istekler arası bekleme
MAX_COMMENTS = 20       # kayıt başına en fazla yorum
MAX_COMMENT_CHARS = 3000

# Otomatik test botlarının yorumları bilgi taşımaz, bunları atıyoruz
BOT_NAMES = {"hadoop qa", "hadoopqa", "hudson", "asf github bot", "githubbot",
             "genericqa", "jenkins"}
BOT_TEXT_PATTERNS = [
    r"^\s*[-+]1 overall",
    r"\(x\)\s*\*?\{color:red\}-1 overall",
    r"Integrated in .*(Jenkins|Hudson|build)",
    r"SUCCESS: Integrated in",
    r"FAILURE: Integrated in",
]


def get_with_retry(session, url, params, retries=5):
    """Geçici hatalarda (429, 5xx, ağ kopması) bekleyip tekrar dener."""
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=60)
        except requests.RequestException as e:
            wait = 5 * 2 ** attempt
            print(f"  ağ hatası: {e} -> {wait}s sonra tekrar")
            time.sleep(wait)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = int(r.headers.get("Retry-After", 5 * 2 ** attempt))
            print(f"  HTTP {r.status_code} -> {wait}s sonra tekrar")
            time.sleep(wait)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("Çok fazla başarısız deneme")


def clean_wiki(text):
    """JIRA wiki biçimlendirmesini sadeleştirir, kod bloklarını korur."""
    if not text:
        return ""
    text = re.sub(r"\{(code|noformat)(:[^}]*)?\}", "\n```\n", text)
    text = re.sub(r"\{(quote|color|panel)(:[^}]*)?\}", "", text)
    text = re.sub(r"\[~([^\]]+)\]", r"@\1", text)                  # [~kullanici]
    text = re.sub(r"\[([^|\]]+)\|([^\]]+)\]", r"\1 (\2)", text)    # [metin|link]
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_bot(author, body):
    names = {(author.get("displayName") or "").lower(), (author.get("name") or "").lower()}
    if names & BOT_NAMES:
        return True
    return any(re.search(p, body or "", re.IGNORECASE) for p in BOT_TEXT_PATTERNS)


def select_comments(comments):
    """Çok yorum varsa ilk ve son yorumları tut (çözüm genelde sonlarda yazılır)."""
    if len(comments) <= MAX_COMMENTS:
        return comments
    half = MAX_COMMENTS // 2
    return comments[:half] + comments[-half:]


def to_record(issue, project_label):
    f = issue["fields"]
    key = issue["key"]
    summary = f.get("summary") or ""
    description = clean_wiki(f.get("description"))

    comments = []
    for c in (f.get("comment") or {}).get("comments", []):
        author = c.get("author") or {}
        body = c.get("body") or ""
        if is_bot(author, body):
            continue
        body = clean_wiki(body)[:MAX_COMMENT_CHARS]
        if len(body) < 20:
            continue
        comments.append({
            "author": author.get("displayName", ""),
            "created": c.get("created"),
            "body": body,
        })
    comments = select_comments(comments)

    parts = [f"Summary: {summary}"]
    if description:
        parts.append(f"Description:\n{description}")
    if comments:
        parts.append("Comments:\n" + "\n\n".join(f"- {c['author']}: {c['body']}" for c in comments))

    return {
        "id": f"jira-{key}",
        "source": "jira",
        "url": BROWSE_URL + key,
        "title": f"[{key}] {summary}",
        "text": "\n\n".join(parts),
        "description": description,
        "comments": comments,
        "metadata": {
            "key": key,
            "project": project_label,
            "issue_type": (f.get("issuetype") or {}).get("name"),
            "priority": (f.get("priority") or {}).get("name"),
            "created": f.get("created"),
            "resolved": f.get("resolutiondate"),
            "affects_versions": [v["name"] for v in f.get("versions") or []],
            "fix_versions": [v["name"] for v in f.get("fixVersions") or []],
            "components": [c["name"] for c in f.get("components") or []],
        },
    }


def fetch_query(session, label, jql, out_f, limit=None):
    start, total, written, pbar = 0, None, 0, None
    while True:
        params = {"jql": jql, "startAt": start, "maxResults": PAGE_SIZE, "fields": ",".join(FIELDS)}
        data = get_with_retry(session, SEARCH_URL, params)
        if total is None:
            total = data.get("total", 0)
            print(f"  [{label}] JIRA'nın bulduğu toplam kayıt: {total}")
            pbar = tqdm(total=min(total, limit) if limit else total, desc=label)
        issues = data.get("issues", [])
        if not issues:
            break
        for issue in issues:
            out_f.write(json.dumps(to_record(issue, label), ensure_ascii=False) + "\n")
            written += 1
            pbar.update(1)
            if limit and written >= limit:
                break
        if limit and written >= limit:
            break
        start += len(issues)
        if start >= total:
            break
        time.sleep(SLEEP_SECONDS)
    if pbar:
        pbar.close()
    return written


def main():
    parser = argparse.ArgumentParser(description="Apache JIRA HDFS kayıtlarını indirir")
    parser.add_argument("--out", default="data/raw/jira.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="Her sorgu için en fazla kayıt (deneme için)")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = "hdfs-rag-research (TUBITAK 2209-B student project)"

    total = 0
    with out_path.open("w", encoding="utf-8") as out_f:
        for label, jql_list in QUERIES.items():
            for i, jql in enumerate(jql_list, 1):
                try:
                    n = fetch_query(session, label, jql, out_f, args.limit)
                    print(f"{label}: {n} kayıt (sorgu {i})")
                    total += n
                    if n == 0 and i < len(jql_list):
                        print(f"{label}: sorgu {i} sonuç döndürmedi, sıradaki sorgu deneniyor")
                        continue
                    break
                except RuntimeError as e:
                    print(f"{label} sorgu {i} çalışmadı: {e}")
            else:
                print(f"UYARI: {label} için hiçbir sorgu çalışmadı!")
    print(f"Toplam {total} kayıt -> {out_path}")


if __name__ == "__main__":
    main()
