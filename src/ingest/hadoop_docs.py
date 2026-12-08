"""
Apache Hadoop resmi HDFS dokümanlarını indirir ve temiz metne çevirir.

Ne yapar?
  1) HDFS doküman sayfalarını gezer (sol menüdeki linkleri takip ederek)
  2) Her sayfanın sadece ana içeriğini alır (menü, üst/alt bilgi atılır)
  3) Başlıkları "## Başlık" şeklinde korur (sonra bölümlere göre parçalamak için)
  4) hdfs-default.xml'deki her konfigürasyon ayarını ayrı kayıt olarak kaydeder
     (hata çözümlerinde sık geçen dfs.* ayarları için çok faydalı)

Çalıştırma:
  python src/ingest/hadoop_docs.py
  python src/ingest/hadoop_docs.py --max-pages 5   # deneme için

Çıktı:
  data/raw/hadoop_docs.jsonl
"""
import argparse
import json
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urldefrag, urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE = "https://hadoop.apache.org/docs/current/hadoop-project-dist/"
CRAWL_PREFIX = BASE + "hadoop-hdfs/"
START_URLS = [CRAWL_PREFIX + "HdfsUserGuide.html", CRAWL_PREFIX + "HdfsDesign.html"]

# HDFS klasörü dışında ama işimize yarayan birkaç sayfa (bunlardan link takip edilmez)
EXTRA_PAGES = [
    BASE + "hadoop-common/ClusterSetup.html",
    BASE + "hadoop-common/CommandsManual.html",
    BASE + "hadoop-common/FileSystemShell.html",
]
CONFIG_XML = CRAWL_PREFIX + "hdfs-default.xml"

BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "p", "li", "pre", "tr", "dt", "dd"]
CONTAINER_TAGS = ["p", "li", "pre", "tr", "dd"]


def fetch(session, url):
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200:
                return r
            print(f"  HTTP {r.status_code}: {url}")
            return None
        except requests.RequestException as e:
            print(f"  ağ hatası ({e}), tekrar deneniyor")
            time.sleep(3 * (attempt + 1))
    return None


def extract_main(soup):
    """Sayfanın ana içerik bölümünü bulur, menü vb. kısımları siler."""
    main = soup.select_one("#contentBox") or soup.select_one("div.main") or soup.find("main") or soup.body
    for bad in main.select("script, style, nav, #leftColumn, #banner, #breadcrumbs, #footer, .breadcrumbs"):
        bad.decompose()
    return main


def to_markdown(container):
    """HTML'i başlıkları ve kod bloklarını koruyan sade metne çevirir."""
    lines = []
    for el in container.find_all(BLOCK_TAGS):
        # Başka bir blok elemanın içindeyse atla (aynı metni iki kez yazmamak için)
        if el.find_parent(CONTAINER_TAGS) is not None:
            continue
        name = el.name
        if name == "pre":
            txt = el.get_text().rstrip()
            if txt.strip():
                lines.append(f"```\n{txt}\n```")
            continue
        if name == "tr":
            cells = [c.get_text(" ", strip=True) for c in el.find_all(["td", "th"])]
            if any(cells):
                lines.append(" | ".join(cells))
            continue
        txt = el.get_text(" ", strip=True)
        if not txt:
            continue
        if name.startswith("h"):
            lines.append("\n" + "#" * int(name[1]) + " " + txt)
        elif name == "li":
            lines.append("- " + txt)
        else:
            lines.append(txt)
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def page_record(url, html_bytes):
    soup = BeautifulSoup(html_bytes, "lxml")
    raw_title = soup.title.get_text(strip=True) if soup.title else url
    version = re.search(r"Apache Hadoop ([\d.]+)", raw_title)
    title = re.split(r"\s+[–-]\s+", raw_title)[-1]   # "Apache Hadoop 3.4.1 – HDFS Users Guide" -> "HDFS Users Guide"
    text = to_markdown(extract_main(soup))
    slug = url.rsplit("/", 1)[-1].replace(".html", "")
    return soup, {
        "id": f"doc-{slug}",
        "source": "hadoop_docs",
        "url": url,
        "title": title,
        "text": text,
        "metadata": {
            "hadoop_version": version.group(1) if version else None,
            "doc_type": "guide",
        },
    }


def crawl(session, max_pages):
    queue = deque(START_URLS)
    seen = set(START_URLS)
    records = []
    pbar = tqdm(desc="doküman sayfaları", unit="sayfa")
    while queue and len(records) < max_pages:
        url = queue.popleft()
        r = fetch(session, url)
        if r is None:
            continue
        soup, rec = page_record(url, r.content)
        if len(rec["text"]) > 200:
            records.append(rec)
            pbar.update(1)
        # Sadece HDFS doküman klasöründeki .html linklerini takip et
        for a in soup.find_all("a", href=True):
            link, _ = urldefrag(urljoin(url, a["href"]))
            if link.startswith(CRAWL_PREFIX) and link.endswith(".html") and link not in seen:
                seen.add(link)
                queue.append(link)
        time.sleep(0.5)
    pbar.close()
    return records


def extra_pages(session):
    records = []
    for url in EXTRA_PAGES:
        r = fetch(session, url)
        if r is not None:
            records.append(page_record(url, r.content)[1])
        time.sleep(0.5)
    return records


def config_records(session):
    """hdfs-default.xml -> her ayar için bir kayıt."""
    r = fetch(session, CONFIG_XML)
    if r is None:
        return []
    soup = BeautifulSoup(r.content, "xml")
    records = []
    for prop in soup.find_all("property"):
        name = prop.find("name").get_text(strip=True) if prop.find("name") else None
        if not name:
            continue
        value = prop.find("value").get_text(strip=True) if prop.find("value") else ""
        desc = prop.find("description").get_text(" ", strip=True) if prop.find("description") else ""
        desc = re.sub(r"\s+", " ", desc)
        records.append({
            "id": f"doc-config-{name}",
            "source": "hadoop_docs",
            "url": CONFIG_XML,
            "title": f"Configuration: {name}",
            "text": f"HDFS configuration property `{name}` (default value: `{value or 'empty'}`). {desc}",
            "metadata": {"doc_type": "config", "property": name, "default": value},
        })
    return records


def main():
    parser = argparse.ArgumentParser(description="Hadoop HDFS dokümanlarını indirir")
    parser.add_argument("--max-pages", type=int, default=150)
    parser.add_argument("--out", default="data/raw/hadoop_docs.jsonl")
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "hdfs-rag-research (TUBITAK 2209-B student project)"

    records = crawl(session, args.max_pages)
    records += extra_pages(session)
    configs = config_records(session)
    records += configs

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(records) - len(configs)} sayfa + {len(configs)} konfigürasyon ayarı -> {out_path}")


if __name__ == "__main__":
    main()
