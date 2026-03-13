"""
╔══════════════════════════════════════════════════════════════════╗
║        RAG CHATBOT — cars-dataset-with-prices                   ║
║        Gemini API  |  ChromaDB  |  LangChain  |  Streamlit      ║
╚══════════════════════════════════════════════════════════════════╝

Mimari:
  3_rag_cars_dataset.jsonl
          │  embed (GoogleGenerativeAIEmbeddings)
          ▼
     ChromaDB (yerel, kalıcı)
          │  similarity_search (top_k)
          ▼
  RAG Context + Math Tools
          │
  Gemini (Function Calling)
          │
    Streamlit Arayüzü

Python 3.14 uyumluluğu:
  LangChain 1.x'in Agent API'si Python 3.14'te Pydantic V1 çakışması
  nedeniyle çalışmıyor. Bu uygulama google-generativeai SDK'yı DOĞRUDAN
  kullanarak Function Calling özelliğini kendisi yönetiyor; böylece hiçbir
  Pydantic V1 bağımlılığı kalmıyor.
"""

# ─────────────────────────────────────────────────────────────────
# KOLAY DEĞİŞTİRİLEBİLİR AYARLAR
# ─────────────────────────────────────────────────────────────────
JSONL_PATH          = "3_rag_cars_dataset.jsonl"
CHROMA_PERSIST_DIR  = "./chroma_db"
COLLECTION_NAME     = "cars_rag"
EMBEDDING_MODEL     = "models/text-embedding-004"
GEMINI_MODEL        = "gemini-2.0-flash"
TOP_K               = 5      # RAG: kaç belge getirilsin
TEMPERATURE         = 0.2    # Daha analitik/belirleyici cevaplar
BATCH_SIZE          = 200    # ChromaDB'ye toplu ekleme boyutu
# ─────────────────────────────────────────────────────────────────

import os
import json
import re
import time
import pandas as pd
import streamlit as st

from dotenv import load_dotenv

# LangChain – sadece embedding + vektör DB (Pydantic-safe bileşenler)
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Doğrudan Google Generative AI SDK (Pydantic V1 gerektirmiyor)
import google.generativeai as genai

# ─────────────────────────────────────────────────────────────────
# API ANAHTARINI YÜKLEYİN (.env dosyasından)
# ─────────────────────────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 1: MATEMATİKSEL ARAÇLAR                                  ║
# ║  Gemini'ye tanıtılan fonksiyonlar — Function Calling için        ║
# ╚══════════════════════════════════════════════════════════════════╝

# Gemini Function Calling: fonksiyonları "Tool Declarations" olarak
# tanımlayıp modele veriyoruz. Model hangi fonksiyonu çağıracağına
# karar verir, biz de sonucu geri enjekte ederiz.

def _do_calculate_average(criteria_column: str,
                           criteria_value: str,
                           target_column: str) -> str:
    """
    Verilen kritere göre filtrelenmiş araçların belirli bir sütun
    ortalamasını hesaplar.

    Örnek:
      "BMW araçlarının ortalama beygir gücü?"
       → criteria_column='Company', criteria_value='BMW',
          target_column='Power(HP)'
    """
    csv_path = "1_cleaned_cars.csv"
    if not os.path.exists(csv_path):
        return "Hata: '1_cleaned_cars.csv' bulunamadı. Önce 1_clean.py çalıştırın."

    df = pd.read_csv(csv_path, low_memory=False)

    col = criteria_column.strip()
    if col not in df.columns:
        return f"'{criteria_column}' sütunu bulunamadı. Mevcut: {', '.join(df.columns)}"

    mask = df[col].astype(str).str.lower().str.contains(
        criteria_value.lower(), na=False
    )
    filtered = df[mask]
    if filtered.empty:
        return f"'{criteria_value}' kriterine uyan kayıt bulunamadı."

    if target_column not in df.columns:
        return f"'{target_column}' sütunu bulunamadı."

    def extract_num(val):
        m = re.search(r'[\d]+\.?\d*', str(val).replace(",", ""))
        return float(m.group()) if m else None

    vals = filtered[target_column].apply(extract_num).dropna()
    if vals.empty:
        return f"'{target_column}' sütununda sayısal veri bulunamadı."

    return (
        f"Sonuç: {criteria_value} için '{target_column}' ortalaması = "
        f"{vals.mean():,.2f} ({len(vals)} araç verisi kullanıldı)"
    )


def _do_unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """
    Otomotiv birimlerini dönüştürür.
    Desteklenenler: HP↔KW, MPH↔KMH
    """
    FACTORS = {
        ("HP",  "KW") : 0.7457,
        ("KW",  "HP") : 1.34102,
        ("MPH", "KMH"): 1.60934,
        ("KMH", "MPH"): 0.62137,
    }
    f = from_unit.strip().upper()
    t = to_unit.strip().upper()
    key = (f, t)
    if key not in FACTORS:
        supported = ", ".join(f"{a}→{b}" for a, b in FACTORS)
        return f"Desteklenmeyen dönüşüm: {from_unit}→{to_unit}. Desteklenenler: {supported}"

    result = value * FACTORS[key]
    return (
        f"{value:,.2f} {from_unit.upper()} = {result:,.4f} {to_unit.upper()} "
        f"(çarpan: {FACTORS[key]})"
    )


# Gemini Function Calling için Tool Declarations
# Bu yapı, modele "bu fonksiyonları çağırabilirsin" diye söyler.
TOOL_DECLARATIONS = [
    {
        "name": "calculate_average",
        "description": (
            "Bir kritere göre filtrelenmiş araçların belirli bir sütunundaki "
            "değerlerin ortalamasını hesaplar. "
            "Örnek: BMW'nin ortalama HP'si, Diesel araçların ortalama ağırlığı."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "criteria_column": {
                    "type": "string",
                    "description": "Filtreleme için kullanılacak sütun (örn: Company, Fuel, Segment, Drive Type)"
                },
                "criteria_value": {
                    "type": "string",
                    "description": "Filtre değeri (büyük/küçük harf farketmez)"
                },
                "target_column": {
                    "type": "string",
                    "description": "Ortalaması alınacak sütun (örn: Power(HP), Torque(Nm), Unladen Weight)"
                }
            },
            "required": ["criteria_column", "criteria_value", "target_column"]
        }
    },
    {
        "name": "unit_converter",
        "description": (
            "Otomotiv birimlerini dönüştürür. "
            "HP↔KW (beygir gücü↔kilowatt) veya MPH↔KMH (mil/saat↔km/saat)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "Dönüştürülecek sayısal değer"
                },
                "from_unit": {
                    "type": "string",
                    "description": "Kaynak birim: HP, KW, MPH veya KMH"
                },
                "to_unit": {
                    "type": "string",
                    "description": "Hedef birim: HP, KW, MPH veya KMH"
                }
            },
            "required": ["value", "from_unit", "to_unit"]
        }
    }
]

# Fonksiyon çağrılarını işleyen yönlendirici
TOOL_ROUTER = {
    "calculate_average": _do_calculate_average,
    "unit_converter"   : _do_unit_converter,
}


# ╔══════════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 2: VEKTÖR VERİ TABANI                                     ║
# ╚══════════════════════════════════════════════════════════════════╝

def load_jsonl(path: str) -> list[Document]:
    """JSONL dosyasını LangChain Document listesine dönüştürür."""
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs.append(Document(
                page_content=obj["page_content"],
                metadata=obj.get("metadata", {}),
            ))
    return docs


@st.cache_resource(show_spinner="🔧 Vektör veritabanı hazırlanıyor...")
def get_vectorstore() -> Chroma:
    """
    ChromaDB vektör deposunu döndürür.

    İlk çalıştırmada:
      • JSONL okunur → Google API ile embed edilir → ChromaDB'ye yazılır.

    Sonraki çalıştırmalarda:
      • Kalıcı dizin varsa ve koleksiyon doluysa sadece yükler.
      • Bu sayede her başlangıçta API çağrısı yapılmaz (maliyet/hız avantajı).

    @st.cache_resource: Streamlit'te tek nesne tüm oturumlarda paylaşılır.
    """
    if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
        st.error("❌ .env dosyasında GEMINI_API_KEY eksik!")
        st.stop()

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )

    # Eğer dolu bir koleksiyon varsa yükle
    if os.path.exists(CHROMA_PERSIST_DIR):
        try:
            vs = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=CHROMA_PERSIST_DIR,
            )
            if vs._collection.count() > 0:
                n = vs._collection.count()
                st.sidebar.success(f"✅ ChromaDB yüklendi ({n:,} vektör)")
                return vs
        except Exception:
            pass

    # Sıfırdan oluştur
    st.sidebar.info("📦 İlk kurulum: JSONL okunuyor ve embed ediliyor...")
    docs = load_jsonl(JSONL_PATH)

    vs = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    total = len(docs)
    bar = st.sidebar.progress(0, text="Embedding işleniyor...")
    for i in range(0, total, BATCH_SIZE):
        batch = docs[i : i + BATCH_SIZE]
        vs.add_documents(batch)
        pct = min((i + BATCH_SIZE) / total, 1.0)
        bar.progress(pct, text=f"{min(i+BATCH_SIZE, total):,}/{total:,} belge")
        time.sleep(0.05)   # API rate-limit için bekle

    bar.empty()
    st.sidebar.success(f"✅ ChromaDB hazır ({total:,} vektör)")
    return vs


# ╔══════════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 3: GEMİNİ FUNCTION CALLING DÖNGÜSÜ                       ║
# ╚══════════════════════════════════════════════════════════════════╝

def retrieve_context(vectorstore: Chroma, query: str) -> tuple[str, list]:
    """
    ChromaDB'den TOP_K en alakalı belgeyi getirir.

    Döndürür:
      context_str: Prompt'a eklenecek birleşik metin
      source_docs: UI'de kaynak olarak gösterilecek Document listesi
    """
    docs = vectorstore.similarity_search(query, k=TOP_K)
    parts = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        header = f"[Belge {i}] {m.get('Company','?')} {m.get('Model','?')}"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts), docs


def run_gemini_with_tools(
    user_query: str,
    context_str: str,
    history: list,
) -> tuple[str, list[dict]]:
    """
    Gemini'yi Function Calling döngüsüyle çalıştırır.

    Döngü adımları:
      1. Sohbet geçmişi + RAG context + kullanıcı sorusu gönderilir.
      2. Gemini bir araç çağırmak isteyebilir (function_call).
      3. İlgili Python fonksiyonu çalıştırılır ve sonuç modele verilir.
      4. Model son cevabı üretir.

    Args:
      user_query  : Kullanıcının sorusu
      context_str : ChromaDB'den gelen RAG içeriği
      history     : Önceki mesajlar (sohbet sürekliliği için)

    Returns:
      (cevap_metni, araç_adım_listesi)
    """
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        tools=TOOL_DECLARATIONS,
        system_instruction=(
            "Sen bir araba veri analisti ve uzman danışmansın.\n"
            "Verilen BAĞLAM BELGELERİ, bir araba veritabanından alınmış ilgili kayıtlardır.\n"
            "Görevin:\n"
            "1. Kullanıcının sorusunu bağlam belgeleriyle yanıtla.\n"
            "2. Matematiksel hesap gerekirse (ortalama, birim çevirme) uygun aracı çağır.\n"
            "3. Emin olmadığın bilgileri 'veritabanında bu bilgiye ulaşamadım' diyerek kabul et.\n"
            "4. Türkçe cevap ver.\n\n"
            f"BAĞLAM BELGELERİ:\n{context_str}"
        ),
        generation_config=genai.types.GenerationConfig(
            temperature=TEMPERATURE,
        ),
    )

    # Sohbet başlat (önceki geçmişle)
    chat = model.start_chat(history=history)
    response = chat.send_message(user_query)

    tool_steps = []  # Hangi araçlar çağrıldı
    max_iters  = 5   # Sonsuz döngü koruması
    iteration  = 0

    # Function Calling döngüsü
    while iteration < max_iters:
        iteration += 1
        candidate = response.candidates[0]

        # Araç çağrısı var mı?
        has_function_call = any(
            part.function_call.name
            for part in candidate.content.parts
            if hasattr(part, "function_call") and part.function_call.name
        )

        if not has_function_call:
            break  # Araç yok → son cevap geldi

        # Her araç çağrısını işle
        function_responses = []
        for part in candidate.content.parts:
            if not (hasattr(part, "function_call") and part.function_call.name):
                continue

            fn_name = part.function_call.name
            fn_args = dict(part.function_call.args)

            # İlgili Python fonksiyonunu çalıştır
            if fn_name in TOOL_ROUTER:
                fn_result = TOOL_ROUTER[fn_name](**fn_args)
            else:
                fn_result = f"Bilinmeyen araç: {fn_name}"

            tool_steps.append({
                "tool"  : fn_name,
                "args"  : fn_args,
                "result": fn_result,
            })

            function_responses.append(
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=fn_name,
                        response={"result": fn_result},
                    )
                )
            )

        # Araç sonuçlarını modele gönder
        response = chat.send_message(function_responses)

    # Nihai text cevabı topla
    final_text = "".join(
        part.text
        for part in response.candidates[0].content.parts
        if hasattr(part, "text") and part.text
    )
    return final_text or "Cevap üretilemedi.", tool_steps


# ╔══════════════════════════════════════════════════════════════════╗
# ║  BÖLÜM 4: STREAMLİT KULLANICI ARAYÜZÜ                           ║
# ╚══════════════════════════════════════════════════════════════════╝

def main():
    # ── Sayfa yapılandırması ──────────────────────────────────────
    st.set_page_config(
        page_title="🚗 Car RAG Chatbot",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Başlık ve açıklama ────────────────────────────────────────
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.title("🚗 Car RAG Chatbot")
        st.markdown(
            "**Gemini API** × **ChromaDB** × **LangChain** ile güçlendirilmiş "
            "araba bilgisi chatbotu. Doğal dilde soru sorun; yapay zeka veri tabanında arar ve cevaplar."
        )
    st.divider()

    # ── Yan panel ─────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Sistem Bilgisi")

        if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
            st.error(
                "❌ API anahtarı eksik!\n\n"
                "`.env` dosyası oluşturun:\n```\nGEMINI_API_KEY=API_ANAHTARINIZ\n```"
            )
            st.stop()

        key_display = GEMINI_API_KEY[:6] + "..." + GEMINI_API_KEY[-4:]
        st.success(f"🔑 API Anahtarı: `{key_display}`")
        st.divider()
        st.markdown(f"**Model:** `{GEMINI_MODEL}`")
        st.markdown(f"**Embedding:** `{EMBEDDING_MODEL}`")
        st.markdown(f"**Top-K:** `{TOP_K}` belge")
        st.markdown(f"**Temperature:** `{TEMPERATURE}`")
        st.divider()

        if st.button("🗑️ Sohbeti Sıfırla", use_container_width=True):
            st.session_state.messages      = []
            st.session_state.gemini_history = []
            st.rerun()

        st.divider()
        st.caption("💡 **Örnek Sorular:**")
        examples = [
            "BMW'nin en güçlü modeli hangisi?",
            "300 HP kaç KW eder?",
            "Alfa Romeo araçlarının ortalama HP'si?",
            "150 mph kaç km/h'dir?",
            "Diesel yakıtlı Sport SUV öner.",
            "Tesla araçları hakkında ne biliyorsun?",
        ]
        for q in examples:
            st.caption(f"• {q}")

    # ── Oturum değişkenleri ───────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages       = []   # Streamlit UI mesaj geçmişi
        st.session_state.gemini_history = []   # Gemini SDK sohbet geçmişi

    # ── Vektör DB yükle (ilk kez embed, sonra disk'ten oku) ───────
    vectorstore = get_vectorstore()

    # ── Geçmiş mesajları göster ───────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Kaynak belgeler
            if msg.get("sources"):
                with st.expander("📚 RAG Kaynakları"):
                    for src in msg["sources"]:
                        m = src.metadata
                        st.markdown(
                            f"**{m.get('Company','?')} {m.get('Model','?')}** "
                            f"| ⛽ {m.get('Fuel','?')} "
                            f"| 🏷️ {m.get('Segment','?')} "
                            f"| 💰 {m.get('Price','?')}"
                        )

            # Araç çağrı adımları
            if msg.get("tool_steps"):
                with st.expander("🔧 Araç Kullanımı (Function Calling)"):
                    for step in msg["tool_steps"]:
                        st.markdown(
                            f"- **{step['tool']}**(`{step['args']}`)  \n"
                            f"  → {step['result']}"
                        )

    # ── Kullanıcı girişi ──────────────────────────────────────────
    user_input = st.chat_input("Sorunuzu yazın... (Örn: BMW'nin en hızlı modeli?)")

    if user_input:
        # Kullanıcı mesajını göster
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Asistan cevabını üret
        with st.chat_message("assistant"):
            with st.spinner("🧠 Veri tabanında aranıyor ve cevap üretiliyor..."):
                try:
                    # 1. RAG: ChromaDB'den ilgili belgeleri getir
                    context_str, source_docs = retrieve_context(vectorstore, user_input)

                    # 2. Gemini: RAG bağlamı ve araçlarla cevap üret
                    answer, tool_steps = run_gemini_with_tools(
                        user_query  = user_input,
                        context_str = context_str,
                        history     = st.session_state.gemini_history,
                    )

                    # 3. Cevabı göster
                    st.markdown(answer)

                    # 4. RAG kaynaklarını göster
                    if source_docs:
                        with st.expander("📚 RAG Kaynakları"):
                            for src in source_docs:
                                m = src.metadata
                                st.markdown(
                                    f"**{m.get('Company','?')} {m.get('Model','?')}** "
                                    f"| ⛽ {m.get('Fuel','?')} "
                                    f"| 🏷️ {m.get('Segment','?')} "
                                    f"| 💰 {m.get('Price','?')}"
                                )

                    # 5. Araç adımlarını göster
                    if tool_steps:
                        with st.expander("🔧 Araç Kullanımı (Function Calling)"):
                            for step in tool_steps:
                                st.markdown(
                                    f"- **{step['tool']}**(`{step['args']}`)  \n"
                                    f"  → {step['result']}"
                                )

                    # 6. Gemini sohbet geçmişini güncelle
                    st.session_state.gemini_history.extend([
                        {"role": "user",  "parts": [user_input]},
                        {"role": "model", "parts": [answer]},
                    ])

                    # 7. Streamlit mesaj geçmişine kaydet
                    st.session_state.messages.append({
                        "role"      : "assistant",
                        "content"   : answer,
                        "sources"   : source_docs,
                        "tool_steps": tool_steps,
                    })

                except Exception as e:
                    err = f"❌ Hata: {str(e)}"
                    st.error(err)
                    st.session_state.messages.append({
                        "role": "assistant", "content": err
                    })


# ─────────────────────────────────────────────────────────────────
# BAŞLAT
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
