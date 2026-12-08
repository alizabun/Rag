"""
BM25 için kelimelere ayırıcı (tokenizer).

Neden hazır tokenizer yerine bunu yazdık?
  Hazır tokenizer'lar metni sadece boşluklardan böler. HDFS loglarındaki Java adları
  ise tek parça halinde gelir:
      dfs.DataNode$PacketResponder
  Böyle kalırsa "PacketResponder" araması bu satırı BULAMAZ. Bu fonksiyon onu
  aranabilir parçalara ayırır:
      dfs.datanode$packetresponder, dfs, datanode, packetresponder, packet, responder

  Ayrıca her logda farklı olan değerleri (blok numarası, IP, uzun sayılar) tek bir
  ortak kelimeye çevirir; böylece aramada gürültü yapmazlar.
"""
import re

# Aramada anlamı olmayan çok sık İngilizce kelimeler
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at",
    "for", "and", "or", "it", "this", "that", "with", "as", "by", "from", "if", "not", "no",
    "but", "so", "we", "i", "you", "can", "will", "do", "does", "have", "has", "there", "which",
}


def normalize(text):
    """Her logda farklı olan değerleri sabit kelimelere çevirir."""
    text = re.sub(r"blk_-?\d+(_\d+)?", " blkid ", text)                 # blk_-1608999687919862906 -> blkid
    text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b", " ipaddr ", text)  # 10.250.19.102:50010    -> ipaddr
    text = re.sub(r"\b\d{5,}\b", " numval ", text)                       # 1226291400491          -> numval
    return text


def split_camel_case(word):
    """PacketResponder -> ['packet', 'responder']"""
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", word)
    return [p.lower() for p in parts]


def tokenize(text):
    tokens = []
    # Önce harf/rakam ve . $ _ işaretlerinden oluşan "kelimeleri" bul
    for word in re.findall(r"[A-Za-z0-9_.$]+", normalize(text)):
        word = word.strip("._$")
        if not word:
            continue
        tokens.append(word.lower())                       # bütün hali: dfs.datanode$packetresponder

        pieces = [p for p in re.split(r"[._$]", word) if p]
        if len(pieces) > 1:
            tokens.extend(p.lower() for p in pieces)      # nokta/$ ile bölünmüş: dfs, datanode, ...

        for p in pieces:
            camel = split_camel_case(p)
            if len(camel) > 1:
                tokens.extend(camel)                      # CamelCase bölünmüş: packet, responder

    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


if __name__ == "__main__":
    # Hızlı deneme: python src/indexing/bm25_tokenizer.py
    example = "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating"
    print(tokenize(example))
