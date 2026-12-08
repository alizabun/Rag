"""
ADIM 2b: Temizlenmiş belgeleri arama için parçalara (chunk) böler.

Girdi : data/processed/documents.jsonl   (clean.py'nin çıktısı)
Çıktı : data/processed/chunks.jsonl      (1 satır = 1 parça)

Çalıştırma:
  python src/processing/chunk.py

Kullanılan hazır araçlar (LangChain):
  - Document                        : metin + bilgi (kaynak, tarih...) tutan kutu
  - MarkdownHeaderTextSplitter      : doküman sayfalarını başlıklarına göre böler
  - RecursiveCharacterTextSplitter  : uzun metni token sayarak ~380 tokenlık parçalara böler
"""
import json
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

INPUT_FILE = "data/processed/documents.jsonl"
OUTPUT_FILE = "data/processed/chunks.jsonl"

EMBED_MODEL = "BAAI/bge-large-en-v1.5"  # 3. adımda kullanacağımız embedding modeli
CHUNK_SIZE = 380      # parça boyu (token). Model en fazla 512 okur; başlığa da yer kalsın
CHUNK_OVERLAP = 50    # ardışık parçalar arasında tekrar eden kısım (token)


# ------------------------------------------------------------------
# 1) Bölücüleri hazırla
# ------------------------------------------------------------------
# Parça boyunu karakterle değil, embedding modelinin kendi tokenizer'ıyla ölçüyoruz.
# Böylece hiçbir parça modelin okuyabileceğinden uzun olmaz.
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)

text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    # Metni bölerken sırayla bu noktaları dener: önce JIRA yorumları arası,
    # sonra paragraf, satır, cümle arası. Kelime ortasından kesmek en son çare.
    separators=["\n\n- ", "\n\n", "\n", ". ", " ", ""],
)

# Doküman sayfaları için: önce "## Başlık" satırlarından bölümlere ayır
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
)


# ------------------------------------------------------------------
# 2) Belgeleri oku ve LangChain Document'larına çevir
# ------------------------------------------------------------------
def load_documents(path):
    documents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            documents.append(Document(
                page_content=row["text"],
                metadata={
                    **row["metadata"],
                    "doc_id": row["id"],
                    "source": row["source"],
                    "url": row["url"],
                    "title": row["title"],
                },
            ))
    return documents


# ------------------------------------------------------------------
# 3) Her parçanın başına koyacağımız kısa "nereden geldi" başlığı
# ------------------------------------------------------------------
# Örn: [JIRA HDFS-101 | Bug | 2008 | datanode] DFS write pipeline ...
# Bir yorumun ortasından kesilmiş parça bile hangi hatayla ilgili olduğunu taşır.
def make_header(meta):
    if meta["source"] == "jira":
        components = ", ".join(meta.get("components") or [])
        info = " | ".join(x for x in [f"JIRA {meta['key']}", meta.get("issue_type"),
                                      str(meta.get("year") or ""), components] if x)
        summary = meta["title"].split("] ", 1)[-1]
        return f"[{info}] {summary}"

    if meta["source"] == "stackoverflow":
        return f"[Stack Overflow | {meta.get('year')}] {meta['title']}"

    if meta.get("doc_type") == "config":
        return "[Hadoop Config]"

    # Doküman sayfası: sayfa adı > bölüm > alt bölüm
    path = [meta["title"]] + [meta[h] for h in ("h2", "h3") if meta.get(h)]
    return "[Hadoop Docs] " + " > ".join(path)


# ------------------------------------------------------------------
# 4) Parçala
# ------------------------------------------------------------------
def split_into_chunks(documents):
    chunks = []
    for doc in documents:
        # Doküman sayfaları önce başlıklarına göre bölümlere ayrılır
        if doc.metadata.get("doc_type") == "guide":
            sections = markdown_splitter.split_text(doc.page_content)
            for s in sections:
                s.metadata = {**doc.metadata, **s.metadata}
        else:
            sections = [doc]

        # Sonra her bölüm/belge ~380 tokenlık parçalara bölünür
        pieces = text_splitter.split_documents(sections)
        pieces = [p for p in pieces if len(p.page_content) >= 80]   # çok kısa parçalar anlamsız

        for i, piece in enumerate(pieces):
            piece.page_content = make_header(piece.metadata) + "\n" + piece.page_content
            piece.metadata["chunk_id"] = f"{piece.metadata['doc_id']}#{i}"
            piece.metadata["chunk_index"] = i      # 4. adımda komşu parçaları bulmak için
            chunks.append(piece)
    return chunks


# ------------------------------------------------------------------
# 5) Kaydet
# ------------------------------------------------------------------
def save_chunks(chunks, path):
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            row = {"chunk_id": c.metadata["chunk_id"], "text": c.page_content, "metadata": c.metadata}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    documents = load_documents(INPUT_FILE)
    print(f"{len(documents)} belge okundu, parçalanıyor...")

    chunks = split_into_chunks(documents)
    save_chunks(chunks, OUTPUT_FILE)

    # Kısa özet + kontrol: hiçbir parça modelin 512 token sınırını aşmamalı
    token_counts = [len(tokenizer.encode(c.page_content)) for c in chunks]
    print(f"\n{len(chunks)} parça -> {OUTPUT_FILE}")
    print("Kaynaklara göre:", dict(Counter(c.metadata["source"] for c in chunks)))
    print(f"Token: ortalama {sum(token_counts) // len(token_counts)}, en uzun {max(token_counts)}")
    print(f"512 sınırını aşan parça: {sum(t > 512 for t in token_counts)}  (0 olmalı)")
