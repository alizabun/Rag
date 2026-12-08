"""
Raporun yapısı (Pydantic). Alan adları ekibin BENIOKU'sundaki InterventionReport tarifinden.

Neden Pydantic?
  LLM'e "bana şu kutuları doldurarak cevap ver" diyoruz. Gemini cevabı doğrudan bu
  yapıya uygun JSON olarak üretiyor; Pydantic de gelen cevabın gerçekten bu yapıda
  olduğunu kontrol ediyor (eksik alan, yanlış tür varsa hata verir).

Önemli tasarım kararı: raporun HER cümlesi kaynaklı
  LLM serbest metin yazmıyor; "Ne oldu?", "Neden oldu?" ve "Nasıl çözülür?" bölümlerinin her biri
  CÜMLE LİSTESİ. Her cümlenin yanında kaynağı ve kaynaktan birebir alıntısı zorunlu.
  Böylece Doğrulayıcının kontrol etmediği tek bir cümle bile kalmıyor.
"""
from typing import List, Literal

from pydantic import BaseModel, Field

Confidence = Literal["düşük", "orta", "yüksek"]
Safety = Literal["salt_okunur", "dikkat", "tehlikeli"]


# ----------------------------------------------------------------------
# LLM'in dolduracağı kısım
# ----------------------------------------------------------------------
class Statement(BaseModel):
    text: str = Field(description="Tek bir cümle (Türkçe)")
    evidence_ids: List[str] = Field(description="Cümleyi destekleyen kaynaklar, ör. ['E1'] ya da ['A']")
    supporting_quote: str = Field(description="Kaynaktan BİREBİR kopyalanmış kısa alıntı (en fazla 30 kelime)")


class Step(Statement):
    risky: bool = Field(description="Adım veri siliyor/taşıyor ya da kümede geri alınamaz değişiklik yapıyorsa true")


class Command(BaseModel):
    command: str = Field(description="Çalıştırılacak komut, ör. 'hdfs fsck / -list-corruptfileblocks'")
    purpose: str = Field(description="Komutun ne işe yaradığı (Türkçe, tek cümle)")
    safety: Safety = Field(description="salt_okunur: sadece bilgi okur | dikkat: sistemi değiştirir ama geri alınabilir "
                                       "| tehlikeli: veri kaybına yol açabilir (ör. -delete, -move, -rm, format)")
    evidence_ids: List[str] = Field(description="Bu komutun geçtiği/önerildiği kaynaklar, ör. ['E2']")


class LLMReport(BaseModel):
    what_happened: List[Statement] = Field(description="Ne oldu? Bu blokta gözlenenler; her cümle ['A'] kaynağına dayanır")
    why_it_happened: List[Statement] = Field(description="Neden oldu? Mekanizmayı anlatan 2-4 cümle, JIRA/doküman kaynaklarına dayanır")
    confidence: Confidence = Field(description="Kök neden tahminine güven")
    steps: List[Step] = Field(description="Nasıl çözülür? Sıralı adımlar")
    commands: List[Command]


# ----------------------------------------------------------------------
# Doğrulayıcıdan sonraki son rapor (ekibin arayüzüne giden)
# ----------------------------------------------------------------------
ClaimStatus = Literal["dogrulandi", "kismen", "dogrulanamadi", "kaynaksiz"]
Section = Literal["ne_oldu", "neden", "cozum"]


class VerifiedClaim(BaseModel):
    text: str
    evidence_ids: List[str]
    supporting_quote: str
    section: Section
    risky: bool = False
    status: ClaimStatus = "dogrulanamadi"
    match_score: float = 0.0          # alıntının kaynakla benzerliği (0-1)
    copied: bool = False              # cümle, alıntının neredeyse aynısı mı? (kendi cümlesiyle anlatmamış)


class VerifiedCommand(Command):
    in_sources: bool = False          # komut kaynak metinlerinde geçiyor mu?
    syntax_ok: bool = True            # 'hdfs <alt komut>' yazımı geçerli mi?


class InterventionReport(BaseModel):
    block_id: str
    summary: str                      # "Ne oldu?" cümlelerinin birleşimi
    suspected_cause: str              # "Neden oldu?" cümlelerinin birleşimi
    confidence: Confidence
    steps: List[str]
    commands: List[VerifiedCommand]
    claims: List[VerifiedClaim]       # raporun TÜM cümleleri, doğrulama sonuçlarıyla
    evidence_map: dict = Field(default_factory=dict, description="E1 -> gerçek kanıt kimliği ve linki")
    warnings: List[str] = Field(default_factory=list)
    model: str = ""                   # raporu hangi LLM üretti (değerlendirmede gerekli)
