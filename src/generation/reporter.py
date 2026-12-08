"""
RAPORCU (Reporter): köprü paketi + kanıtlar -> Gemini -> yapılandırılmış rapor.

Ekibin beklediği kullanım (BENIOKU_ekip.md):
    Reporter.generate(bridge_out, evidence) -> InterventionReport

API anahtarı ve model adı proje klasöründeki .env dosyasından okunur:
    GEMINI_API_KEY=...
    GEMINI_MODEL=gemini-3.5-flash
"""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from schemas import InterventionReport, LLMReport, VerifiedClaim, VerifiedCommand

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
REPORT_LANGUAGE = os.getenv("REPORT_LANGUAGE", "en").lower()     # "en" = İngilizce, "tr" = Türkçe
LANGUAGE_NAME = {"en": "ENGLISH", "tr": "TURKISH (Türkçe)"}.get(REPORT_LANGUAGE, "ENGLISH")
# Ana model yoğunsa (503) ya da kotası dolduysa (429) sırayla bunlar denenir
# (list_models.py'nin bu hesapta gösterdiği modeller; her birinin kapasitesi ayrıdır,
#  biri yoğunken diğeri genelde cevap verir)
FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash",
                   "gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-pro"]
MAX_SOURCE_CHARS = 2500   # her kaynaktan LLM'e giden en fazla karakter
TRIES_PER_MODEL = 2          # yoğun modelde fazla beklemek yerine hızlıca sıradakine geç
REQUEST_TIMEOUT_MS = 90_000   # bir istek en fazla 90 sn sürebilir (yoksa sonsuza kadar bekleyebiliyor)

INSTRUCTIONS = """IMPORTANT: every "text" field is YOUR OWN sentence, written in {language}.
The quote is the evidence copied from a source; the text explains it in your own words (summarize,
combine, relate it to THIS block). NEVER copy the quote into the text word for word.

You are a senior HDFS site reliability engineer. Write an intervention report
for the anomalous HDFS block described below, using ONLY the numbered sources.

The report is a set of SENTENCE LISTS. Every sentence must cite its sources and include an EXACT
short quote copied word for word from one of them (max 30 words). Never invent a quote. If you
cannot find a supporting quote for a sentence, do not write that sentence.

Sections:
- what_happened: what was observed in THIS block. Cite ["A"] (the anomaly description) and quote it.
  Only state facts that [A] actually contains.
- why_it_happened: 2-4 sentences explaining the MECHANISM (what went wrong in which component and
  how), based on the JIRA/doc sources. Do not just repeat the failure pattern names.
- steps: ordered remediation steps; set "risky" true for steps that delete/move data or make
  irreversible changes.

Rules:
1. Only say that the model judged the block normal / that this may be a false alarm if [A]
   contains a WARNING saying so. If [A] has such a warning: confidence "düşük", say it may be a
   false alarm, and suggest only read-only checks.
   If [A] says that NO lifecycle deviation was found, there is nothing specific to explain:
   why_it_happened must state that no specific cause can be identified for this block. Do NOT
   borrow causes from the sources (they were retrieved by a generic query and may be unrelated).
2. If the sources do not clearly explain the cause, say so honestly and set confidence "düşük".
3. Match the remediation to THIS anomaly, not to HDFS problems in general. Some sources are generic
   guides (e.g. "how to fix corrupt files"); use only the steps that fit. If your analysis says the
   event is likely harmless (e.g. a block that was already deleted), say that no urgent action is
   needed. Suggest risky steps / "tehlikeli" commands ONLY if the sources show that this failure
   leads to permanent data loss or corruption, and say when to use them.
4. Commands: prefer commands that appear in the sources. Label safety:
   "salt_okunur" = only reads information (e.g. hdfs fsck /, hdfs dfsadmin -report),
   "dikkat" = changes cluster state but is reversible,
   "tehlikeli" = may cause data loss (e.g. hdfs dfs -rm, fsck -delete, fsck -move, namenode -format).
   Use correct Hadoop CLI syntax: file operations are "hdfs dfs ..." (not "hdfs fs ..."); sources
   may contain typos, do not copy them.
5. The logs come from an old Hadoop version (2008, around 0.18). Some sources describe newer
   versions; mention it when relevant. Do NOT claim that a bug affects a specific version unless a
   source says so.
6. Write every "text" field in {language} (keep technical terms like DataNode, NameNode,
   pipeline, class names and commands as they are). Quotes stay in the source's language.
   Example (copying = WRONG):
     quote: "Write pipeline failures caused by slow or busy disk may not be handled properly"
     WRONG text: "Write pipeline failures caused by slow or busy disk may not be handled properly."
     GOOD text:  "A slow or overloaded disk on one DataNode in this block's pipeline is a plausible
                  trigger, because such failures are not always handled cleanly."
"""


class Reporter:
    def __init__(self, model=MODEL):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY bulunamadı. Proje klasöründe .env dosyası var mı?")
        # Kütüphanenin kendi (sessiz, uzun süren) tekrar deneme mekanizmasını kapatıyoruz;
        # tekrar denemeyi ve yedek modele geçmeyi call_llm() görünür şekilde yapıyor.
        http_options = types.HttpOptions(timeout=REQUEST_TIMEOUT_MS,
                                         retry_options=types.HttpRetryOptions(attempts=1))
        self.client = genai.Client(api_key=api_key, http_options=http_options)
        self.model = model
        self.used_model = None

    # ------------------------------------------------------------------
    # 1) LLM'e gidecek metni hazırla
    # ------------------------------------------------------------------
    @staticmethod
    def build_prompt(bridge_out, evidence):
        sig = bridge_out.get("signature", {})
        lines = [INSTRUCTIONS.replace("{language}", LANGUAGE_NAME),
                 "\n=== [A] ANOMALY ===", Reporter.anomaly_text(bridge_out)]
        return Reporter._add_sources(lines, evidence)

    @staticmethod
    def anomaly_text(bridge_out):
        """[A] kaynağı: köprünün anomali açıklaması (özet, desenler, uyarılar, olay dizisi)."""
        sig = bridge_out.get("signature", {})
        lines = [bridge_out.get("summary_en", "")]
        if sig.get("failure_patterns"):
            lines.append("Suspected failure patterns: " + ", ".join(sig["failure_patterns"]))
        for w in bridge_out.get("warnings", []):
            lines.append(f"WARNING (from the bridge, in Turkish): {w}")
        if bridge_out.get("log_excerpt"):
            lines.append("Block event sequence (templates):\n" + "\n".join(bridge_out["log_excerpt"][:15]))
        return "\n".join(lines)

    @staticmethod
    def _add_sources(lines, evidence):
        lines.append("\n=== SOURCES ===")
        for i, e in enumerate(evidence, 1):
            lines.append(f"\n[E{i}] ({e.source_type}, found by query '{e.query_id}') {e.title}\n"
                         f"URL: {e.url}\n{e.text[:MAX_SOURCE_CHARS]}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 2) Gemini'yi çağır (yapılandırılmış çıktı + hata olursa tekrar dene)
    # ------------------------------------------------------------------
    def call_llm(self, prompt):
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LLMReport,   # Gemini cevabı bu yapıda üretir
            temperature=0.2,             # düşük = daha tutarlı, daha az "yaratıcı"
        )
        models = [self.model] + [m for m in FALLBACK_MODELS if m != self.model]
        for model in models:
            for attempt in range(1, TRIES_PER_MODEL + 1):
                try:
                    response = self.client.models.generate_content(model=model, contents=prompt, config=config)
                    self.used_model = model
                    if response.parsed is not None:
                        return response.parsed
                    return LLMReport.model_validate_json(response.text)
                except Exception as e:
                    msg = str(e)
                    busy = ("503" in msg or "UNAVAILABLE" in msg            # sunucu geçici olarak yoğun
                            or "timed out" in msg.lower() or "timeout" in msg.lower())
                    quota = "429" in msg or "RESOURCE_EXHAUSTED" in msg    # bu modelin kotası doldu
                    missing = "404" in msg or "NOT_FOUND" in msg           # model adı yok
                    print(f"  [{model}] hata (deneme {attempt}/{TRIES_PER_MODEL}): {msg[:120]}")
                    if missing or (quota and attempt >= 2):
                        break                                              # bu modeli bırak, sıradakine geç
                    time.sleep(30 if quota else 10 * attempt if busy else 5)
            print(f"  {model} çalışmadı, sıradaki modele geçiliyor...")
        raise RuntimeError(f"Hiçbir model cevap vermedi: {models}")

    # ------------------------------------------------------------------
    # 3) Ana fonksiyon: ekibin beklediği arayüz
    # ------------------------------------------------------------------
    def generate(self, bridge_out, evidence):
        prompt = self.build_prompt(bridge_out, evidence)
        llm = self.call_llm(prompt)
        print(f"  (rapor {self.used_model} ile üretildi)")

        # LLM kaynaklara E1, E2... diye atıf yapıyor; bunları gerçek kimliklere çeviriyoruz
        evidence_map = {f"E{i}": {"evidence_id": e.evidence_id, "title": e.title, "url": e.url}
                        for i, e in enumerate(evidence, 1)}
        evidence_map["A"] = {"evidence_id": "anomaly", "title": "Anomali açıklaması (köprü girdisi)",
                             "url": "", "text": self.anomaly_text(bridge_out)}

        claims = []
        for section, items in (("ne_oldu", llm.what_happened), ("neden", llm.why_it_happened), ("cozum", llm.steps)):
            for item in items:
                claims.append(VerifiedClaim(text=item.text, evidence_ids=item.evidence_ids,
                                            supporting_quote=item.supporting_quote, section=section,
                                            risky=getattr(item, "risky", False)))
        return InterventionReport(
            block_id=bridge_out.get("block_id", ""),
            summary=" ".join(s.text for s in llm.what_happened),
            suspected_cause=" ".join(s.text for s in llm.why_it_happened),
            confidence=llm.confidence,
            steps=[s.text for s in llm.steps],
            commands=[VerifiedCommand(**c.model_dump()) for c in llm.commands],
            claims=claims,
            evidence_map=evidence_map,
            warnings=list(bridge_out.get("warnings", [])),
            model=self.used_model or "",
        )
