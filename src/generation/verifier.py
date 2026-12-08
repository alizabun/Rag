"""
DOĞRULAYICI (Verifier): rapordaki her iddianın kaynaklarda gerçekten geçip geçmediğini kontrol eder.

Ekibin beklediği kullanım (BENIOKU_ekip.md):
    Verifier.verify(report, evidence) -> InterventionReport   (iddiaların durumu dolu)

Nasıl çalışır?
  Raporcu LLM'den her iddia için kaynaktan BİREBİR bir alıntı istedik. Doğrulayıcı o alıntıyı
  atıf yapılan kaynağın metninde arar:
    - birebir ya da neredeyse birebir bulunursa  -> "dogrulandi"
    - kısmen benziyorsa                          -> "kismen"
    - bulunamazsa (LLM uydurmuş olabilir)        -> "dogrulanamadi"
    - hiç kaynak gösterilmemişse                 -> "kaynaksiz"
  İddia Türkçe, kaynak İngilizce olduğu için iddianın kendisini değil, alıntıyı karşılaştırıyoruz.
  Bu yöntem dilden bağımsız ve LLM çağırmadığı için bedava ve anlık.
"""
import os
import re
from difflib import SequenceMatcher

# Hadoop komut satırının geçerli alt komutları (resmi Commands Guide'lardan)
VALID_SUBCOMMANDS = {
    "hdfs": {"dfs", "fsck", "dfsadmin", "namenode", "datanode", "secondarynamenode", "balancer",
             "haadmin", "getconf", "debug", "oiv", "oev", "diskbalancer", "ec", "storagepolicies",
             "cacheadmin", "crypto", "version", "envvars", "classpath", "fetchdt", "jmxget", "mover",
             "snapshotDiff", "lsSnapshottableDir", "journalnode", "zkfc", "nfs3", "portmap",
             "dfsrouter", "dfsrouteradmin", "groups", "lsSnapshot"},
    "hadoop": {"fs", "dfs", "jar", "version", "classpath", "distcp", "archive", "checknative",
               "credential", "key", "trace", "conftest", "dtutil", "envvars", "kerbname", "kdiag",
               "daemonlog", "fsck", "dfsadmin", "namenode", "datanode"},
}

VERIFIED = 0.85     # bu benzerliğin üstü: doğrulandı
MIN_QUOTE_WORDS = 3   # bundan kısa alıntı kanıt sayılmaz ("x" ya da "the block" her metinde geçer)
MIN_QUOTE_CHARS = 10  # ("hdfs fsck /" gibi kısa ama anlamlı komut alıntıları geçebilsin)
COPY_THRESHOLD = 0.80  # cümle ile alıntı bundan fazla benziyorsa "kopyala-yapıştır" sayılır
REPORT_LANGUAGE = os.getenv("REPORT_LANGUAGE", "en").lower()
TURKISH_CHARS = set("çğıöşüÇĞİÖŞÜ")
TURKISH_WORDS = {"ve", "bir", "bu", "için", "ile", "olarak", "olabilir", "çalıştırın", "nedeniyle", "değil"}
PARTIAL = 0.60      # bu ile VERIFIED arası: kısmen


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def best_match(quote, source):
    """Alıntının kaynak metindeki en benzer yerle benzerliği (0-1)."""
    quote, source = normalize(quote), normalize(source)
    if not quote:
        return 0.0
    if quote in source:
        return 1.0
    # Alıntı uzunluğunda bir pencereyi kaynak üzerinde kaydırıp en iyi eşleşmeyi bul
    best, size, step = 0.0, len(quote), max(1, len(quote) // 4)
    for start in range(0, max(1, len(source) - size + 1), step):
        window = source[start:start + size]
        best = max(best, SequenceMatcher(None, quote, window).ratio())
    return best


class Verifier:
    def verify(self, report, evidence):
        texts = {f"E{i}": e.text for i, e in enumerate(evidence, 1)}
        if "A" in report.evidence_map:                      # anomali açıklamasının kendisi
            texts["A"] = report.evidence_map["A"].get("text", "")
        all_text = normalize(" ".join(texts.values()))

        # 1) İddialar
        for claim in report.claims:
            # Kopyala-yapıştır kontrolü: kopyalanmış cümle her zaman %100 "doğrulanır", ama bu
            # gerçek bir doğrulama değildir (model anlatmamış, sadece kesip yapıştırmış)
            claim.copied = SequenceMatcher(None, normalize(claim.text),
                                           normalize(claim.supporting_quote)).ratio() >= COPY_THRESHOLD
            cited = [texts[i] for i in claim.evidence_ids if i in texts]
            if not cited:
                claim.status, claim.match_score = "kaynaksiz", 0.0
                continue
            q = claim.supporting_quote.strip()
            if len(q.split()) < MIN_QUOTE_WORDS or len(q) < MIN_QUOTE_CHARS:
                claim.status, claim.match_score = "dogrulanamadi", 0.0
                continue
            score = max(best_match(claim.supporting_quote, t) for t in cited)
            claim.match_score = round(score, 2)
            claim.status = "dogrulandi" if score >= VERIFIED else "kismen" if score >= PARTIAL else "dogrulanamadi"

        # 2) Komutlar (bilinen yazım hatası otomatik düzeltilir: "hdfs fs" diye bir komut yok)
        fixed = False
        for cmd in report.commands:
            if re.match(r"^\s*hdfs fs\s", cmd.command):
                cmd.command = re.sub(r"^\s*hdfs fs\s", "hdfs dfs ", cmd.command)
                fixed = True
        report.steps = [re.sub(r"\bhdfs fs\s", "hdfs dfs ", st) for st in report.steps]
        if fixed:
            report.warnings.append("Doğrulayıcı: kaynaktaki hatalı 'hdfs fs' yazımı 'hdfs dfs' olarak düzeltildi.")
        for cmd in report.commands:
            cmd.in_sources = self.command_in_sources(cmd.command, all_text)
            cmd.syntax_ok = self.command_syntax_ok(cmd.command)

        bad = [c.command for c in report.commands if not c.syntax_ok]
        if bad:
            report.warnings.append(f"Doğrulayıcı: şu komutların yazımı hatalı görünüyor: {bad}")

        # 3) İddiaların yarısından fazlası doğrulanamadıysa güveni bir kademe düşür
        if report.claims:
            weak = sum(c.status in ("dogrulanamadi", "kaynaksiz") for c in report.claims)
            if weak / len(report.claims) > 0.5:
                report.confidence = {"yüksek": "orta", "orta": "düşük"}.get(report.confidence, "düşük")
                report.warnings.append("Doğrulayıcı: iddiaların çoğu kaynaklarda doğrulanamadı, güven düşürüldü.")

        # 4) Güvenlik bariyeri: emin olmadığımız bir raporda veri silebilecek adım önerme
        #    (LLM kurala uymasa bile bu kontrol kodla, kesin olarak uygulanır)
        if report.confidence == "düşük":
            risky_steps = {c.text for c in report.claims if c.section == "cozum" and c.risky}
            dangerous = [c for c in report.commands if c.safety == "tehlikeli"]
            if risky_steps or dangerous:
                report.steps = [s for s in report.steps if s not in risky_steps]
                report.claims = [c for c in report.claims if not (c.section == "cozum" and c.risky)]
                report.commands = [c for c in report.commands if c.safety != "tehlikeli"]
                report.warnings.append("Güvenlik: güven düşük olduğu için veri silebilecek adım/komutlar rapordan çıkarıldı.")

        # 5) Kopyala-yapıştır ve dil kontrolü
        copied = sum(c.copied for c in report.claims)
        if copied:
            report.warnings.append(f"Doğrulayıcı: {copied}/{len(report.claims)} cümle kaynaktan aynen kopyalanmış.")
        if REPORT_LANGUAGE == "tr":
            english = [c for c in report.claims if not self.looks_turkish(c.text)]
            if english:
                report.warnings.append(f"Doğrulayıcı: {len(english)}/{len(report.claims)} cümle Türkçe yazılmamış.")

        # 6) "Ne oldu?" cümleleri anomali girdisinde doğrulanamıyorsa uyar
        wrong = [c.text for c in report.claims if c.section == "ne_oldu" and c.status in ("dogrulanamadi", "kaynaksiz")]
        if wrong:
            report.warnings.append(f"Doğrulayıcı: 'Ne oldu?' kısmındaki şu cümleler girdide doğrulanamadı: {wrong}")
        return report

    @staticmethod
    def command_in_sources(command, all_text):
        """Komutun iskeleti (yol/dosya adları çıkarılmış hali) kaynaklarda AYNEN geçiyor mu?
        ör. 'hdfs fsck /x/y -files -blocks' -> 'hdfs fsck' ve '-files -blocks' parçaları aranır."""
        tokens = [t for t in command.split() if not t.startswith("/") and "/" not in t and "<" not in t]
        if not tokens:
            return False
        head = normalize(" ".join(tokens[:2]))               # ör. "hdfs fsck"
        return re.search(r"(?<![\w-])" + re.escape(head) + r"(?![\w-])", all_text) is not None

    @staticmethod
    def command_syntax_ok(command):
        """'hdfs <alt komut>' / 'hadoop <alt komut>' yapısı geçerli mi? (ör. 'hdfs fs' geçersiz, doğrusu 'hdfs dfs')"""
        tokens = command.split()
        if tokens and tokens[0] == "sudo":
            tokens = tokens[1:]
        if len(tokens) >= 2 and tokens[0] in VALID_SUBCOMMANDS:
            return tokens[1] in VALID_SUBCOMMANDS[tokens[0]]
        return True   # hdfs/hadoop dışındaki komutları (ör. grep) burada denetlemiyoruz

    @staticmethod
    def looks_turkish(text):
        words = set(re.findall(r"\w+", text.lower()))
        return bool(TURKISH_CHARS & set(text)) or len(words & TURKISH_WORDS) >= 2
