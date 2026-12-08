# data/inputs klasör yapısı

| Klasör / dosya | Ne? | RAG kullanır mı? |
|---|---|---|
| `kopru_girdileri/kopru_ciktilari_160.jsonl` | **Asıl girdi.** Köprünün 160 bloğun her biri için ürettiği paket (her satır = 1 blok) | ✅ Evet |
| `kopru_girdileri/okunakli_ornekler/` | Yukarıdaki 160 bloktan seçilmiş 6 tanesi, okunması kolay olsun diye ayrı dosyalar halinde | Aynı veri, okumak için |
| `kopru_girdileri/BENIOKU_ekip.md` | Ekibin açıklama notu (alanların anlamı, beklenen arayüz) | Talimat |
| `ham_girdiler/lstm_ham_cikti_ornegi.json` | Emin'in LSTM modelinin köprüden ÖNCEKİ ham çıktısı (bir örnek) | ❌ Hayır, köprü bunu işler |
| `degerlendirme/cevap_anahtari_160.csv` | 160 bloğun gerçek etiketi ve model kararı | ❌ **Asla.** Sadece 7. adımda değerlendirme için (RAG görürse kopya çekmiş olur) |
| `eski_yapay_ornekler/` | İlk gün yapay veriyle üretilmiş eski örnekler | ❌ Geçersiz, arşiv |
