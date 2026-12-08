"""
API anahtarının çalıştığını test eder ve kullanılabilir Gemini modellerini listeler.

Çalıştırma:
  python src/generation/list_models.py
Listeden bir model seçip .env dosyasındaki GEMINI_MODEL satırına yazabilirsin.
"""
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Metin üretebilen modeller:")
for m in client.models.list():
    actions = getattr(m, "supported_actions", None) or []
    if "generateContent" in actions and ("flash" in m.name or "pro" in m.name):
        print("  ", m.name.replace("models/", ""))

model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
print(f"\n.env'deki model ({model}) deneniyor...")
try:
    reply = client.models.generate_content(model=model, contents="Say 'OK' in one word.")
    print("Cevap:", reply.text.strip(), "-> anahtar ve model çalışıyor.")
except Exception as e:
    msg = str(e)
    print(f"Bu model çalışmadı: {msg[:200]}")
    if "503" in msg or "UNAVAILABLE" in msg:
        print("-> Geçici yoğunluk. Anahtar ve model adı DOĞRU; birkaç dakika sonra tekrar dene.")
        print("   (Rapor üretirken bu durumda otomatik olarak yedek modellere geçilir.)")
    else:
        print("Yukarıdaki listeden başka bir model adını .env dosyasındaki GEMINI_MODEL satırına yaz.")
