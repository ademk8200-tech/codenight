"""
=============================================================
ADIM 3: CHUNKING & METADATA HAZIRLIĞI (RAG Formatı)
=============================================================
Bu betik 2_textualized_cars.json dosyasını okuyarak vektör veri
tabanına (ChromaDB, FAISS, Pinecone vb.) ya da LangChain /
LlamaIndex belge akışına doğrudan aktarılmaya hazır JSONL formatı
üretir.
Çıktı: 3_rag_cars_dataset.jsonl

RAG için neden bu format?
---------------------------------
Her araç için üretilen paragraf zaten yeterince kısa (~200-400 token)
olduğundan bu veri setinde "1 kayıt = 1 chunk" stratejisi uygundur.
Büyük PDF veya makale gibi uzun belgelerde paragraf/cümle bazlı
bölme gerekir; bu betik mimariyi esnek tutmak için opsiyonel token
sınırlı chunking de destekler (MAX_TOKENS sabiti).

JSONL seçilmesinin nedeni:
  • Her satır bağımsız bir JSON nesnesi → büyük dosyalarda satır
    satır akış işleme (streaming ingestion) mümkün.
  • LangChain Document formatı ile birebir örtüşür.
  • ChromaDB, Pinecone, Weaviate gibi araçlar JSONL doğrudan okur.

LangChain Document yapısı karşılaştırması:
  Document(page_content="...", metadata={...})
       ↕  JSONL satırındaki
  {"page_content": "...", "metadata": {...}}
"""

import json
import os
import re

# ─────────────────────────────────────────────
# 0. YAPILANDIRMA
# ─────────────────────────────────────────────
INPUT_FILE  = "2_textualized_cars.json"
OUTPUT_FILE = "3_rag_cars_dataset.jsonl"

# Token sınırı (yaklaşık kelime sayısı).
# Bu veri setinde paragraflar genellikle 80-200 kelime arasında
# kaldığından MAX_TOKENS=400 ile bölme gerçekleşmez; ancak ileride
# daha uzun metin eklenirse güvenlik ağı görevi görür.
MAX_TOKENS = 400  # yaklaşık kelime sayısı

# ─────────────────────────────────────────────
# 1. METİNLEŞTİRİLMİŞ VERİYİ OKU
# ─────────────────────────────────────────────
print("[1/4] Metinleştirilmiş veri okunuyor...")
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    records = json.load(f)
print(f"      → {len(records):,} kayıt yüklendi.")

# ─────────────────────────────────────────────
# 2. TOKEN SAYACI (basit kelime tabanlı tahmin)
# ─────────────────────────────────────────────
def approx_token_count(text: str) -> int:
    """
    Gerçek tokenizer yerine basit kelime sayısı kullanır.
    GPT/Gemini tokenizer'ları genellikle kelime + 1-2 ek token üretir,
    bu yüzden kelime sayısı × 1.3 ≈ gerçek token sayısı.
    Amacımız güvenlik sınırı koymak, kesin ölçüm değil.
    """
    return len(text.split())


def split_into_chunks(text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """
    Metni max_tokens kelime sınırına göre cümle sınırlarından böler.
    Tek bir cümle max_tokens'ı aşarsa zorla böler.
    """
    if approx_token_count(text) <= max_tokens:
        return [text]  # Bölmeye gerek yok

    # Cümle sınırlarına böl
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current_chunk, current_count = [], [], 0

    for sent in sentences:
        sent_len = approx_token_count(sent)
        if current_count + sent_len > max_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk, current_count = [], 0
        current_chunk.append(sent)
        current_count += sent_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks if chunks else [text]

# ─────────────────────────────────────────────
# 3. RAG JSONL YAZI
# ─────────────────────────────────────────────
print("[2/4] RAG belgeleri oluşturuluyor ve yazılıyor...")
total_chunks = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
    for record in records:
        original_id = record["id"]
        full_text   = record["text"]
        metadata    = record["metadata"]

        chunks = split_into_chunks(full_text)

        for chunk_idx, chunk_text in enumerate(chunks):
            # LangChain / LlamaIndex Document formatı ile uyumlu yapı
            rag_doc = {
                # ── Ana içerik alanı ──────────────────────────────────
                # LangChain: Document.page_content
                # LlamaIndex: TextNode.text
                "page_content": chunk_text,

                # ── Metadata ─────────────────────────────────────────
                # Vektör DB tarafında filtreleme, facet arama ve
                # hibrit (dense + sparse) arama için kullanılır.
                #
                # Örnek LangChain kullanımı:
                #   vectorstore.similarity_search(
                #       "yakıt tasarruflu aile arabası",
                #       filter={"Fuel": "Diesel", "Segment": "Medium SUV"}
                #   )
                "metadata": {
                    **metadata,
                    "source"    : "cars-dataset-with-prices.csv",
                    "record_id" : original_id,
                    "chunk_idx" : chunk_idx,         # Bölünmüş chunk'larda sıra
                    "chunk_total": len(chunks),      # Kaç parçaya bölündü
                },
            }
            out_f.write(json.dumps(rag_doc, ensure_ascii=False) + "\n")
            total_chunks += 1

print(f"[3/4] Yazma tamamlandı.")

# ─────────────────────────────────────────────
# 4. ÖZET VE ÖRNEK
# ─────────────────────────────────────────────
print(f"[4/4] Özet:")
print(f"      → Giriş kayıt sayısı : {len(records):,}")
print(f"      → Toplam chunk sayısı : {total_chunks:,}")
print(f"      → Çıktı dosyası       : '{OUTPUT_FILE}'")

# İlk satırı örnek göster
with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
    first_line = json.loads(f.readline())

print("\nÖrnek JSONL satırı (ilk belge):")
print("-" * 60)
print(f"page_content → {first_line['page_content'][:200]}...")
print(f"metadata     → {first_line['metadata']}")
print("-" * 60)
print("\n✅ Adım 3 tamamlandı.")
print(f"\n🚀 '{OUTPUT_FILE}' dosyası vektör veri tabanına aktarılmaya hazır!")
print("""
LangChain örnek kod:
─────────────────────
from langchain.schema import Document
import json

docs = []
with open("3_rag_cars_dataset.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        docs.append(Document(
            page_content=obj["page_content"],
            metadata=obj["metadata"]
        ))

# ChromaDB veya FAISS'e ekle:
# vectorstore = Chroma.from_documents(docs, embedding=embeddings)
# vectorstore = FAISS.from_documents(docs, embedding=embeddings)
""")
