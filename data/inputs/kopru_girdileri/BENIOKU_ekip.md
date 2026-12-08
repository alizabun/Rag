# Köprü → RAG girdileri (gerçek örnekler)

Bu paketteki her şey Emin'in LSTM modelinin gerçek çıktısından, bizim köprüden geçirilerek üretildi.
Format, daha önce gönderilen `ornek1_yazma_hatasi_bridge.json` ile **aynı** (`BridgeOutput`, sürüm 1.0).
O dosya ilk gün yapay veriyle üretilmişti; bunlar gerçek.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `ornekler/` | Elle seçilmiş 6 örnek, okunaklı JSON |
| `bridge_outputs_160.jsonl` | Emin'in 160 demo bloğunun tamamı, satır başına bir `BridgeOutput` |
| `bloklar.csv` | 160 bloğun gerçek etiketi, model kararı, grubu ve köprünün bulduğu arıza deseni |

Örnekler:

1. `1_yazma_hatti_arizasi.json`: yazma sırasında hata var, yazmanın bittiğini gösteren olaylar (E9, E11, E26) yok.
2. `2_silme_tutarsizligi.json`: DataNode silinecek bloğu bulamamış (E20).
3. `3_kopya_kaydedilmemis.json`: NameNode kopyaların bir kısmını kaydetmemiş; birden fazla desen tetikleniyor.
4. `4_eksik_kopya_yanlis_alarm.json`: model anomali dedi ama blok aslında normal (yanlış alarm).
5. `5_kacirilan_silme.json`: model normal dedi ama blok aslında anormal. Köprü yine de arıza desenini buluyor.
6. `6_normal_blok.json`: normal blok. Tek bir genel sorgu var; bunlar normalde RAG'a gönderilmez.

Gruplar: 60 yakalanan, 40 yanlış alarm, 30 kaçırılan, 30 normal.

## Hangi alanı ne için kullanacaksın

- **`queries`: aramanın asıl girdisi.** Bir anomali için 1–6 sorgu geliyor. Her sorguda:
  - `text`: İngilizce sorgu metni (doküman ve JIRA İngilizce olduğu için).
  - `purpose`: `symptom` (belirti), `cause` (neden), `remediation` (çözüm), `case_lookup` (geçmiş vaka).
  - `weight`: Sorgunun önemi. Sonuçları birleştirirken (ör. RRF) çarpan olarak kullan.
  - `filters.source_types`: Hangi kaynakta aranmalı: `doc`, `command`, `jira`. Boşsa hepsinde.
  - `filters.components`: İlgili HDFS bileşenleri (ör. `dfs.DataNode`). Parçalarında bileşen bilgisi varsa filtre ya da öne çıkarma için.
- **`summary_en`**: LLM'e verilecek İngilizce anomali özeti. Rapor üretme isteminin (prompt) "sorun nedir" kısmı.
- **`signature`**: Anomalinin yapılandırılmış hâli. Doğrulamada işe yarar; rapordaki iddialar buradaki olaylarla çelişmemeli.
  - `problem_events`: Normalde olmaması gereken olaylar.
  - `missing_events`: Olması gerekip hiç olmayan olaylar.
  - `deficit_events`: Beklenenden az görülen olaylar.
  - `failure_patterns`: Köprünün bulduğu arıza türleri, güçlüden zayıfa.
  - `events[]`: Her olayın açıklaması, gözlenen ve beklenen sayısı.
- **`summary_tr`**: Arayüzde gösterilen Türkçe özet. Senin kullanman gerekmiyor.
- **`log_excerpt`**: Emin'in verisinde ham log satırı değil, bloğun şablon dizisi var (o veri setinde ham satırlar tutulmuyor).

## Bizim senden beklediğimiz

Arayüzler repoda `arayuz_kopru/pipeline/interfaces.py` dosyasında. Kısaca:

```python
Retriever.retrieve(queries: list[RetrievalQuery], k=5) -> list[Evidence]
Reporter.generate(bridge_out: BridgeOutput, evidence: list[Evidence]) -> InterventionReport
Verifier.verify(report, evidence) -> InterventionReport   # iddiaların durumu dolu
```

- **`Evidence`**: `evidence_id`, `source_type` (doc/command/jira), `title`, `url`, `text`, `score`, `query_id`.
- **`InterventionReport`**: `summary`, `suspected_cause`, `confidence` (düşük/orta/yüksek), `steps[]`, `commands[]` (her komutun güvenlik etiketiyle: salt_okunur / dikkat / tehlikeli), `claims[]` (her iddianın kaynak kimlikleriyle). Bunlar arayüzde doğrudan görünecek.

Bu üç sınıfı yazdığında, hattaki yer tutucuların yerine yalnızca `pipeline/factory.py` içinde bir satır değişiyor.

## Köprü deneyi için gereken iki dosya

Deney "köprü sorguları ham loga göre daha iyi belge getiriyor mu?" sorusunu ölçüyor (Recall@5, MRR, nDCG@5). Kodu hazır, şu iki dosya gerekiyor:

**1. `chunks.jsonl`**: bilgi tabanındaki parçalar, satır başına bir parça.
```json
{"chunk_id": "doc-0012", "text": "...", "source_type": "doc", "title": "...", "url": "...", "components": ["dfs.DataNode"]}
```

**2. `gold.jsonl`**: her anomali bloğu için hangi parçaların gerçekten ilgili olduğu.
```json
{"block_id": "blk_6747323096784349069", "relevant": ["doc-0012", "jira-0004"]}
```

Blokları `bloklar.csv` dosyasından seç (en az 30–50 anomali bloğu iyi olur; her arıza deseninden birkaç tane). Çalıştırma komutu:

```bash
python -m experiments.bridge_experiment --gold gold.jsonl --chunks chunks.jsonl --out results/
```
