# HDFS RAG: Anomali Kök Neden Analizi

TÜBİTAK 2209-B projesi, RAG modülü. LSTM anomali modelinin işaretlediği HDFS bloklarını alır;
Apache JIRA, Stack Overflow ve Hadoop dokümanlarından oluşan bilgi tabanında hibrit arama
(FAISS + BM25 + reranker) yapar ve Gemini ile kaynaklı, doğrulanmış bir müdahale raporu üretir.

## Hızlı başlangıç

1. Python 3.11+ kur. Ekran kartı varsa önce CUDA'lı PyTorch:
   `pip install torch --index-url https://download.pytorch.org/whl/cu126` (yoksa `pip install torch`)
2. `pip install -r requirements.txt`
3. `.env.example` dosyasını `.env` adıyla kopyala, kendi Gemini anahtarını yaz.
4. İndeksleri edin (GitHub'da yok, boyutları 100 MB sınırını aşıyor). İki yol:
   - **Hazır indeksler:** Ali'den `indexes/` klasörünü (zip, ~300 MB) al, proje köküne koy.
   - **Baştan üret:** Adım 1 (veri toplama) → Adım 2 (temizleme/parçalama) → Adım 3 (indeksleme).
5. Dene: `python src/generation/run_report.py`

Klasörler: `src/ingest` (veri toplama), `src/processing` (temizleme, parçalama), `src/indexing`
(FAISS + BM25), `src/retrieval` (arama / Bulucu), `src/generation` (Raporcu + Doğrulayıcı),
`data/inputs` (köprü girdileri, bkz. `data/inputs/KLASOR_YAPISI.md`).

---


## Kurulum
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma (proje klasörünün içinden)
Önce küçük bir deneme yap, çıktıya bak, sonra tamamını çek:

```bash
# 1) Hadoop dokümanları (birkaç dakika)
python src/ingest/hadoop_docs.py --max-pages 5      # deneme
python src/ingest/hadoop_docs.py                    # tamamı

# 2) JIRA kayıtları (tamamı ~1 saat sürebilir)
python src/ingest/jira.py --limit 50                # deneme
python src/ingest/jira.py                           # tamamı

# 3) Stack Overflow (önce API anahtarı al: https://stackapps.com/apps/oauth/register)
set SE_API_KEY=anahtarin                            # Windows
python src/ingest/stackoverflow.py --max-pages 1    # deneme
python src/ingest/stackoverflow.py                  # tamamı
```

## Çıktılar
`data/raw/` klasöründe her kaynak için bir `.jsonl` dosyası oluşur. Her satır bir kayıttır
ve hepsi aynı ortak formattadır:

```json
{"id": "...", "source": "jira | stackoverflow | hadoop_docs",
 "url": "...", "title": "...", "text": "...", "metadata": {...}}
```

İlk kaydı görmek için:
```bash
python -c "import json;print(json.dumps(json.loads(open('data/raw/jira.jsonl',encoding='utf-8').readline()),indent=2,ensure_ascii=False))"
```

---

# Adım 2: Temizleme ve Parçalama

İki ayrı dosya, sırayla çalıştırılır:

```bash
pip install -r requirements.txt
python src/processing/clean.py    # 2a: temizle + filtrele  -> data/processed/documents.jsonl
python src/processing/chunk.py    # 2b: parçala             -> data/processed/chunks.jsonl
```

- `clean.py`: gürültü yorumları, birim testi kayıtlarını, HDFS dışı eski kayıtları ve okunamayan
  satırları atar. Neyin neden atıldığı `data/processed/clean_stats.json` dosyasına yazılır.
- `chunk.py`: LangChain'in hazır bölücüleriyle belgeleri ~380 tokenlık parçalara böler ve her
  parçanın başına kaynağını yazar. Sonunda "512 sınırını aşan parça: 0" görmelisin.

İlk çalıştırmada bge tokenizer'ı internetten indirilir (birkaç MB). "PyTorch was not found"
uyarısı normaldir, bu adımda PyTorch gerekmez.

---

# Adım 3: İndeksleme (FAISS + BM25)

**1) Ekran kartı destekli PyTorch'u kur** (normal `pip install torch` bazen sadece CPU sürümünü kurar):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

**2) Ekran kartının görüldüğünü kontrol et** (`True NVIDIA GeForce RTX 3080 Ti` yazmalı):
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**3) Diğer kütüphaneleri kur ve indeksleri oluştur:**
```bash
pip install -r requirements.txt
python src/indexing/build_index.py
```
İlk çalıştırmada bge-large modeli indirilir (~1.3 GB). Çıktılar `indexes/` klasörüne yazılır.

**4) Aramayı dene:**
```bash
python src/indexing/search_test.py
python src/indexing/search_test.py "DataXceiver writeBlock IOException"
```

---

# Adım 4: Hibrit Arama + Reranker

```bash
python src/retrieval/retrieval_test.py
python src/retrieval/retrieval_test.py --context "DataXceiver writeBlock IOException"
```
İlk çalıştırmada bge-reranker-large modeli indirilir (~2.2 GB).

Akış: FAISS (top-30) + BM25 (top-30) → RRF ile birleştirme → her belgeden en iyi parça (20 aday)
→ reranker ile yeniden puanlama (top-5) → komşu parçalarla bağlamı genişletme.
Başka kodlardan kullanım: `from retriever import HybridRetriever`

---

# Adım 5: Köprü girdileriyle Bulucu (Retriever)

Girdi: `data/inputs/kopru_girdileri/kopru_ciktilari_160.jsonl` (klasör yapısı: `data/inputs/KLASOR_YAPISI.md`)

```bash
python src/retrieval/bridge_test.py            # 6 okunaklı örnek
python src/retrieval/bridge_test.py --all      # 160 bloğun hepsi -> results/kanitlar_160.jsonl
```

Kod içinden kullanım (ekibin arayüzü):
```python
from bridge_retriever import BridgeRetriever
retriever = BridgeRetriever()
evidence = retriever.retrieve(block["queries"], k=5)   # -> list[Evidence]
```

---

# Adım 6: Raporcu (Gemini) + Doğrulayıcı

API anahtarı proje klasöründeki `.env` dosyasında (koda yazılmaz, GitHub'a gönderilmez):
```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.5-flash
```

```bash
pip install -r requirements.txt
python src/generation/list_models.py        # anahtarı test et, modelleri listele
python src/generation/run_report.py         # 1 örnek blok için uçtan uca rapor
python src/generation/run_report.py --examples
```
Raporlar `results/raporlar/<blok>.json` dosyasına kaydedilir.
