"""
=============================================================
ADIM 2: VERİYİ METİNE DÖNÜŞTÜRME (Textualization)
=============================================================
Bu betik 1_cleaned_cars.csv dosyasını okuyarak her araba için
zengin, okunabilir bir metin paragrafı üretir.
Çıktı: 2_textualized_cars.json

RAG için neden bu adım önemli?
---------------------------------
Embedding modelleri (text-embedding-004 vb.) birden fazla alanı
tek bir semantik vektöre sıkıştıramaz. Veriler tablo halinde
ayrı kolonlarda kaldığında "V8, 260 HP" gibi bir kullanıcı
sorusuna sadece o iki kolonu tutan fragment yeterli cevap veremez.
Tüm araç bilgisini tek bir tutarlı paragrafa dönüştürmek şu faydaları
sağlar:
  • Araçları bütünsel bağlamda temsil eder.
  • "Yakıt verimli Avrupa SEDan"  gibi soyut sorgulara bile eşleşme
    sağlar.
  • Metadata ayrı saklandığından hibrit (filtreli) arama da mümkün
    kalır.
"""

import pandas as pd
import json
import os

# ─────────────────────────────────────────────
# 0. YOLLAR
# ─────────────────────────────────────────────
INPUT_FILE  = "1_cleaned_cars.csv"
OUTPUT_FILE = "2_textualized_cars.json"

# ─────────────────────────────────────────────
# 1. TEMİZLENMİŞ VERİYİ OKU
# ─────────────────────────────────────────────
print("[1/3] Temizlenmiş veri okunuyor...")
df = pd.read_csv(INPUT_FILE, low_memory=False)
print(f"      → {len(df):,} satır yüklendi.")

# ─────────────────────────────────────────────
# 2. HER SATIR İÇİN METİN ŞABLONU OLUŞTUR
# ─────────────────────────────────────────────

def safe(val, default="bilinmiyor"):
    """NaN ve 'Bilinmiyor'/'Belirtilmemiş' değerlerini düzgün işler."""
    if pd.isna(val):
        return default
    s = str(val).strip()
    if s.lower() in ("bilinmiyor", "belirtilmemiş", "nan", ""):
        return default
    return s

def row_to_text(row) -> str:
    """
    Bir DataFrame satırını okunabilir bir paragraf metnine dönüştürür.
    Şablon, arama sorgularında geçebilecek tüm kritik bilgileri kapsar:
    marka, model, üretim yılı, kasa tipi, segment, yakıt, güç, tork,
    iletim, hız, tüketim, fiyat, trim özeti.
    """
    company     = safe(row.get("Company"))
    model       = safe(row.get("Model"))
    serie       = safe(row.get("Serie"))
    body_style  = safe(row.get("Body style"))
    segment     = safe(row.get("Segment"))
    prod_years  = safe(row.get("Production years"))
    cylinders   = safe(row.get("Cylinders"))
    displacement= safe(row.get("Displacement"))
    power       = safe(row.get("Power(HP)"))
    torque      = safe(row.get("Torque(Nm)"))
    fuel_sys    = safe(row.get("Fuel System"))
    fuel        = safe(row.get("Fuel"))
    fuel_cap    = safe(row.get("Fuel capacity"))
    top_speed   = safe(row.get("Top Speed"))
    accel       = safe(row.get("Acceleration 0-62 Mph (0-100 kph)"))
    drive       = safe(row.get("Drive Type"))
    gearbox     = safe(row.get("Gearbox"))
    mpg         = safe(row.get("Combined mpg"))
    weight      = safe(row.get("Unladen Weight"))
    cargo       = safe(row.get("Cargo Volume"))
    spec_sum    = safe(row.get("Specification summary"))
    price       = safe(row.get("Estimated_Price"), default="belirtilmemiş")

    # — Ana tanıtım cümlesi —
    text = (
        f"{company} markasının {model} modeli"
        + (f" ({serie} serisi)" if serie != model and serie != "bilinmiyor" else "")
        + f", {prod_years} yılları arasında üretilmiş"
        + (f" bir {segment}" if segment != "bilinmiyor" else "")
        + (f" {body_style}" if body_style != "bilinmiyor" else "")
        + " aracıdır."
    )

    # — Motor ve güç bilgileri —
    motor_parts = []
    if displacement != "bilinmiyor":
        motor_parts.append(f"{displacement} motor hacmine sahip")
    if cylinders != "bilinmiyor":
        motor_parts.append(f"{cylinders} silindirli")
    if fuel != "bilinmiyor":
        motor_parts.append(f"{fuel} yakıtlı")
    if fuel_sys != "bilinmiyor":
        motor_parts.append(f"{fuel_sys} sistemli")
    if motor_parts:
        text += " Bu araç " + ", ".join(motor_parts) + " bir motorla donatılmıştır."

    # — Performans —
    perf_parts = []
    if power != "bilinmiyor":
        perf_parts.append(f"{power} güç")
    if torque != "bilinmiyor":
        perf_parts.append(f"{torque} tork üretmektedir")
    if perf_parts:
        text += " Motor " + " ve ".join(perf_parts) + "."

    if top_speed != "bilinmiyor":
        text += f" Maksimum hız {top_speed} olarak ölçülmüştür."
    if accel != "bilinmiyor":
        text += f" 0-100 km/s ivmelenmesi {accel} saniyedir."

    # — Şanzıman ve çekiş —
    trans_parts = []
    if drive != "bilinmiyor":
        trans_parts.append(drive)
    if gearbox != "bilinmiyor":
        trans_parts.append(f"{gearbox} vites kutusu")
    if trans_parts:
        text += " Güç aktarımı " + " ve ".join(trans_parts) + " ile sağlanmaktadır."

    # — Yakıt ekonomisi ve ağırlık —
    if mpg != "bilinmiyor":
        text += f" Birleşik yakıt tüketimi {mpg} olarak belirtilmiştir."
    if fuel_cap != "bilinmiyor":
        text += f" Depo kapasitesi {fuel_cap}."
    if weight != "bilinmiyor":
        text += f" Araç ağırlığı {weight}."
    if cargo != "bilinmiyor":
        text += f" Bagaj hacmi {cargo}."

    # — Trim/teknik özet —
    if spec_sum != "bilinmiyor":
        text += f" Teknik özet: {spec_sum}."

    # — Fiyat —
    text += f" Tahmini piyasa fiyatı: {price}."

    return text.strip()


print("[2/3] Her satır için metin oluşturuluyor...")
records = []
for idx, row in df.iterrows():
    text = row_to_text(row)
    
    # Metadata: filtreleme ve hibrit arama için ayrı saklanır
    metadata = {
        "Company"   : safe(row.get("Company"),     default="Bilinmiyor"),
        "Model"     : safe(row.get("Model"),        default="Bilinmiyor"),
        "Serie"     : safe(row.get("Serie"),        default="Bilinmiyor"),
        "Body_Style": safe(row.get("Body style"),   default="Bilinmiyor"),
        "Segment"   : safe(row.get("Segment"),      default="Bilinmiyor"),
        "Fuel"      : safe(row.get("Fuel"),         default="Bilinmiyor"),
        "Drive_Type": safe(row.get("Drive Type"),   default="Bilinmiyor"),
        "Prod_Years": safe(row.get("Production years"), default="Bilinmiyor"),
        "Price"     : safe(row.get("Estimated_Price"),  default="Bilinmiyor"),
    }
    
    records.append({
        "id"      : int(idx),
        "text"    : text,
        "metadata": metadata,
    })

# ─────────────────────────────────────────────
# 3. JSON OLARAK KAYDET
# ─────────────────────────────────────────────
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print(f"[3/3] Metinleştirilmiş veri kaydedildi → '{OUTPUT_FILE}'")
print(f"      → {len(records):,} kayıt")
print("\nÖrnek metin (ilk kayıt):")
print("-" * 60)
print(records[0]["text"])
print("-" * 60)
print("\n✅ Adım 2 tamamlandı.")
