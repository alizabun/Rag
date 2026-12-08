"""
Stack Overflow'dan "hdfs" etiketli ve kabul edilmiş (accepted) cevabı olan
soruları, kabul edilen cevaplarıyla birlikte indirir (Stack Exchange API).

ÖNEMLİ: Anahtarsız günlük kota 300 istek, anahtarla 10.000 istek.
Ücretsiz anahtar almak için: https://stackapps.com/apps/oauth/register
Anahtarı şöyle ver:
  Linux/Mac:  export SE_API_KEY="anahtarin"
  Windows:    set SE_API_KEY=anahtarin
  veya        python src/ingest/stackoverflow.py --key anahtarin

Çalıştırma:
  python src/ingest/stackoverflow.py                     # sadece "hdfs" etiketi
  python src/ingest/stackoverflow.py --tags hdfs hadoop  # birden fazla etiket
  python src/ingest/stackoverflow.py --max-pages 2       # deneme için

Çıktı:
  data/raw/stackoverflow.jsonl
Lisans: Stack Overflow içeriği CC BY-SA'dır; her kayıtta link ve yazar saklanıyor.
"""
import argparse
import html
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

API = "https://api.stackexchange.com/2.3"


def api_get(session, endpoint, params, key):
    params = dict(params, site="stackoverflow")
    if key:
        params["key"] = key
    for attempt in range(5):
        try:
            r = session.get(f"{API}/{endpoint}", params=params, timeout=60)
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            wait = 5 * 2 ** attempt
            print(f"  hata: {e} -> {wait}s sonra tekrar")
            time.sleep(wait)
            continue
        if "error_id" in data:
            if data["error_id"] == 502:  # throttle_violation: çok hızlı istek
                wait = 60 * (attempt + 1)
                print(f"  API hız sınırı -> {wait}s bekleniyor")
                time.sleep(wait)
                continue
            raise RuntimeError(f"API hatası {data['error_id']}: {data.get('error_message')}")
        if data.get("backoff"):  # API "şu kadar bekle" derse uymak zorunlu
            time.sleep(data["backoff"])
        return data
    raise RuntimeError("Çok fazla başarısız deneme")


def html_to_text(html_str):
    """Soru/cevap HTML'ini düz metne çevirir, kod bloklarını ``` ile korur."""
    soup = BeautifulSoup(html_str or "", "lxml")
    for pre in soup.find_all("pre"):
        pre.replace_with(f"\n```\n{pre.get_text().rstrip()}\n```\n")
    for code in soup.find_all("code"):
        code.replace_with(f"`{code.get_text()}`")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for li in soup.find_all("li"):
        li.insert(0, "- ")
        li.append("\n")
    for tag in soup.find_all(["p", "h1", "h2", "h3", "h4", "blockquote"]):
        tag.append("\n\n")
    text = soup.get_text()
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if ts else None


def fetch_questions(session, tag, key, max_pages):
    # API kuralı: anahtar olmadan 25. sayfadan sonrası istenemez (25 x 100 = 2500 soru)
    if not key and max_pages > 25:
        print("  Anahtar yok: en fazla 25 sayfa (en çok oy alan 2500 soru) çekilecek.")
        max_pages = 25
    questions, page, data = [], 1, {}
    pbar = tqdm(desc=f"sorular [{tag}]", unit="soru")
    while page <= max_pages:
        try:
            data = api_get(session, "search/advanced", {
                "tagged": tag,
                "accepted": "True",      # sadece kabul edilmiş cevabı olanlar
                "sort": "votes",
                "order": "desc",
                "pagesize": 100,
                "page": page,
                "filter": "withbody",
            }, key)
        except RuntimeError as e:
            # Hata olursa o ana kadar toplananları kaybetme, onlarla devam et
            print(f"\n  Durduruldu ({e}). {len(questions)} soru ile devam ediliyor.")
            break
        items = data.get("items", [])
        questions.extend(items)
        pbar.update(len(items))
        if not data.get("has_more"):
            break
        page += 1
        time.sleep(0.5)
    pbar.close()
    print(f"  kalan kota: {data.get('quota_remaining')}")
    return questions


def fetch_answers(session, answer_ids, key):
    answers = {}
    ids = list(answer_ids)
    for i in tqdm(range(0, len(ids), 100), desc="cevaplar"):
        batch = ";".join(str(x) for x in ids[i:i + 100])
        try:
            data = api_get(session, f"answers/{batch}", {"filter": "withbody", "pagesize": 100}, key)
        except RuntimeError as e:
            print(f"\n  Cevaplar durduruldu ({e}). {len(answers)} cevap ile devam ediliyor.")
            break
        for a in data.get("items", []):
            answers[a["answer_id"]] = a
        time.sleep(0.5)
    return answers


def main():
    parser = argparse.ArgumentParser(description="Stack Overflow HDFS soru-cevaplarını indirir")
    parser.add_argument("--tags", nargs="+", default=["hdfs"])
    parser.add_argument("--max-pages", type=int, default=100, help="Etiket başına en fazla sayfa (sayfa=100 soru)")
    parser.add_argument("--key", default=os.environ.get("SE_API_KEY"))
    parser.add_argument("--out", default="data/raw/stackoverflow.jsonl")
    args = parser.parse_args()

    if not args.key:
        print("UYARI: API anahtarı yok, günlük kota 300 istekle sınırlı.")

    session = requests.Session()
    session.headers["User-Agent"] = "hdfs-rag-research (TUBITAK 2209-B student project)"

    # 1) Soruları topla (aynı soru birden fazla etikette çıkarsa bir kez al)
    questions = {}
    for tag in args.tags:
        for q in fetch_questions(session, tag, args.key, args.max_pages):
            if q.get("accepted_answer_id"):
                questions[q["question_id"]] = q
    print(f"Kabul edilmiş cevabı olan {len(questions)} soru bulundu")

    # 2) Kabul edilen cevapları topla
    answers = fetch_answers(session, {q["accepted_answer_id"] for q in questions.values()}, args.key)

    # 3) Kaydet
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for q in questions.values():
            a = answers.get(q["accepted_answer_id"])
            if not a:
                continue
            title = html.unescape(q.get("title", ""))
            q_text = html_to_text(q.get("body"))
            a_text = html_to_text(a.get("body"))
            rec = {
                "id": f"so-{q['question_id']}",
                "source": "stackoverflow",
                "url": q.get("link"),
                "title": title,
                "text": f"Question: {title}\n\n{q_text}\n\nAccepted answer:\n{a_text}",
                "question": q_text,
                "answer": a_text,
                "metadata": {
                    "question_id": q["question_id"],
                    "answer_id": a["answer_id"],
                    "tags": q.get("tags", []),
                    "question_score": q.get("score"),
                    "answer_score": a.get("score"),
                    "view_count": q.get("view_count"),
                    "created": iso(q.get("creation_date")),
                    "question_author": (q.get("owner") or {}).get("display_name"),
                    "answer_author": (a.get("owner") or {}).get("display_name"),
                    "license": "CC BY-SA",
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    print(f"{written} soru-cevap -> {out_path}")


if __name__ == "__main__":
    main()
