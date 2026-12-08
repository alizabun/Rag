"""
BULUCU (Retriever): köprünün sorularını alır, bilgi tabanından en iyi kanıtları getirir.

Ekibin beklediği kullanım (BENIOKU_ekip.md):
    Retriever.retrieve(queries, k=5) -> list[Evidence]

Akış (bir anomali bloğu için):
    köprü soruları (1-6 tane: belirti, sebep, çözüm, benzer vaka)
        │
        ├─ her soru → hibrit arama (FAISS + BM25 + reranker)  [retriever.py]
        │              + köprünün filtreleri PUAN ARTIRICI olarak (kaynak türü, bileşen)
        │
        ├─ tüm soruların sonuçları → ağırlıklı RRF ile tek listede birleştirilir
        │
        └─ en iyi k belge seçilir; her soru TÜRÜNDEN (sebep, çözüm...) en az bir kanıt
           olmasına dikkat edilir → Evidence listesi
"""
import re
from dataclasses import asdict, dataclass

from retriever import HybridRetriever

PER_QUERY_K = 10        # her sorudan alınan belge sayısı
RRF_K = 60
SOURCE_BOOST = 0.2      # kaynak türü filtreye uyuyorsa puan %20 artar
COMPONENT_BOOST = 0.1   # metinde istenen bileşen geçiyorsa puan %10 artar

# Rapor için her türden en az bir kanıt olsun diye bu sırayla yer ayrılır
PURPOSE_PRIORITY = ["cause", "remediation", "case_lookup", "symptom"]
# "Çözüm" için ayrılan yere uygulanabilir adım anlatan kaynak tercih edilir
# (JIRA kayıtları genelde koddaki hatayı anlatır, kullanıcıya "şu komutu çalıştır" demez)
PRACTICAL_SOURCES = {"stackoverflow", "hadoop_docs"}

# Ekibin arayüzü 3 kaynak türü tanıyor: doc, command, jira.
# Stack Overflow için ekip "qa" gibi yeni bir tür eklerse sadece bu satırı değiştir.
STACKOVERFLOW_TYPE = "doc"
COMMAND_DOCS = {"doc-HDFSCommands", "doc-CommandsManual", "doc-FileSystemShell"}


@dataclass
class Evidence:
    """Bir kanıt: rapor yazılırken dayanılacak bir kaynak parçası (alan adları BENIOKU'dan)."""
    evidence_id: str     # ör. "jira-HADOOP-3678#2"
    source_type: str     # "doc" | "command" | "jira"
    title: str
    url: str
    text: str            # LLM'e gidecek metin (bulunan parça + komşuları)
    score: float         # birleşik puan (büyük = daha alakalı)
    query_id: str        # bu kanıtı en çok hangi soru getirdi (ör. "cause-1")

    def to_dict(self):
        return asdict(self)


def get_field(query, name, default=None):
    """Soru sözlük de olabilir (JSON'dan), nesne de (ekibin RetrievalQuery sınıfı); ikisini de oku."""
    if isinstance(query, dict):
        return query.get(name, default)
    return getattr(query, name, default)


class BridgeRetriever:
    def __init__(self, hybrid=None):
        self.hybrid = hybrid or HybridRetriever()
        self.chunks = self.hybrid.chunks
        self.cache = {}   # aynı soru metni tekrar gelirse aramayı tekrarlama (606 sorunun 85'i farklı)

    # ------------------------------------------------------------------
    # Parçanın kaynak türü: doc / command / jira
    # ------------------------------------------------------------------
    def source_type(self, chunk_id):
        meta = self.chunks[chunk_id]["metadata"]
        if meta["source"] == "jira":
            return "jira"
        if meta["source"] == "stackoverflow":
            return STACKOVERFLOW_TYPE
        header = self.chunks[chunk_id]["text"].split("\n", 1)[0]
        if meta["doc_id"] in COMMAND_DOCS or "Commands" in header:
            return "command"
        return "doc"

    # ------------------------------------------------------------------
    # Köprünün filtrelerini puan artırıcıya çevir
    # ------------------------------------------------------------------
    def make_boost(self, filters):
        """Filtreler kesin eleme DEĞİL: uyan parçanın puanı biraz artar, uymayan elenmez.
        (Kesin eleme yapsaydık ör. Stack Overflow'daki iyi çözümler dışarıda kalabilirdi.)"""
        filters = filters or {}
        wanted_types = set(get_field(filters, "source_types", []) or [])
        # "dfs.DataNode$DataXceiver" -> "dataxceiver", "dfs.FSNamesystem" -> "fsnamesystem"
        keywords = {re.split(r"[.$]", c)[-1].lower() for c in (get_field(filters, "components", []) or [])}

        def boost(chunk_id):
            factor = 1.0
            if wanted_types and self.source_type(chunk_id) in wanted_types:
                factor += SOURCE_BOOST
            if keywords:
                text = self.chunks[chunk_id]["text"].lower()
                if any(k in text for k in keywords):
                    factor += COMPONENT_BOOST
            return factor

        return boost

    # ------------------------------------------------------------------
    # Tek bir soru için arama
    # ------------------------------------------------------------------
    def search_one(self, query):
        text = get_field(query, "text")
        if text not in self.cache:
            boost = self.make_boost(get_field(query, "filters"))
            self.cache[text] = self.hybrid.search(text, top_k=PER_QUERY_K, boost=boost)
        return self.cache[text]

    # ------------------------------------------------------------------
    # Ana fonksiyon: ekibin beklediği arayüz
    # ------------------------------------------------------------------
    def retrieve(self, queries, k=5):
        fused = {}       # doc_id -> birleşik puan
        best_hit = {}    # doc_id -> (bu belgeyi en iyi sırada getiren soru, sonuç, sıra)
        by_purpose = {}  # soru türü -> o türdeki soruların getirdiği belgeler (sıralı)

        # 1) Her soruyu ara, sonuçları ağırlıklı RRF ile birleştir
        for query in queries:
            weight = float(get_field(query, "weight", 1.0) or 1.0)
            purpose = get_field(query, "purpose", "symptom")
            for rank, hit in enumerate(self.search_one(query), start=1):
                doc_id = hit["doc_id"]
                fused[doc_id] = fused.get(doc_id, 0.0) + weight / (RRF_K + rank)
                if doc_id not in best_hit or rank < best_hit[doc_id][2]:
                    best_hit[doc_id] = (query, hit, rank)
                by_purpose.setdefault(purpose, []).append((rank, -weight, doc_id))

        ranked = sorted(fused, key=fused.get, reverse=True)

        # 2) Önce her soru türünden en iyi belgeyi al (rapor sebep VE çözüm içersin),
        #    kalan yerleri birleşik puana göre doldur
        selected = []
        for purpose in PURPOSE_PRIORITY:
            options = [doc_id for _, _, doc_id in sorted(by_purpose.get(purpose, [])) if doc_id not in selected]
            if purpose == "remediation":
                practical = [d for d in options if self.document_source(d) in PRACTICAL_SOURCES]
                options = practical or options
            if options:
                selected.append(options[0])
            if len(selected) == k:
                break
        for doc_id in ranked:
            if len(selected) == k:
                break
            if doc_id not in selected:
                selected.append(doc_id)
        selected.sort(key=fused.get, reverse=True)

        # 3) Evidence nesnelerine çevir
        evidence = []
        for doc_id in selected:
            query, hit, _ = best_hit[doc_id]
            chunk_id = self.find_chunk_number(hit)
            evidence.append(Evidence(
                evidence_id=f"{doc_id}#{self.chunks[chunk_id]['metadata']['chunk_index']}",
                source_type=self.source_type(chunk_id),
                title=hit["title"],
                url=hit["url"],
                text=hit["context"],
                score=round(fused[doc_id], 5),
                query_id=get_field(query, "query_id", ""),
            ))
        return evidence

    def document_source(self, doc_id):
        """Belgenin kaynağı: jira / stackoverflow / hadoop_docs"""
        first_chunk = next(iter(self.hybrid.doc_chunks[doc_id].values()))
        return self.chunks[first_chunk]["metadata"]["source"]

    def find_chunk_number(self, hit):
        """Sonuçtaki parçanın chunks listesindeki sıra numarası."""
        index = int(hit["matched_chunk_id"].rsplit("#", 1)[1])
        return self.hybrid.doc_chunks[hit["doc_id"]][index]
