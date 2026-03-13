"""
=============================================================
ADIM 1: VERİ TEMİZLEME (Data Cleaning)
=============================================================
Bu betik ham CSV dosyasını okur, gereksiz/boş kolonları düşürür,
eksik değerleri doldurur ve Estimated_Price kolonunu temizler.
Çıktı: 1_cleaned_cars.csv

RAG için neden bu adım önemli?
---------------------------------
Vektör veri tabanlarına atılan metinler ne kadar temiz ve tutarlı
olursa embedding kalitesi o kadar yüksek olur. Gürültülü veya
tutarsız alan değerleri (boş satırlar, "nan" kelimeleri vb.)
modelin yanlış anlamsal benzerlikler kurmasına yol açar.
"""

import pandas as pd
import re
import os

# ─────────────────────────────────────────────
# 0. YOLLAR
# ─────────────────────────────────────────────
INPUT_FILE  = "cars-dataset-with-prices.csv"
OUTPUT_FILE = "1_cleaned_cars.csv"

# ─────────────────────────────────────────────
# 1. HAM VERİYİ OKU
# ─────────────────────────────────────────────
print("[1/5] Ham veri okunuyor...")
df = pd.read_csv(INPUT_FILE, low_memory=False)
print(f"      → {len(df):,} satır, {len(df.columns)} kolon yüklendi.")

# ─────────────────────────────────────────────
# 2. GEREKSİZ KOLONLARı DÜŞÜR
# ─────────────────────────────────────────────
# Tutulacak kolonlar: RAG aramaları için anlamlı, doluluk oranı yüksek olanlar.
# Elektrikli araçlara özgü ve çoğunlukla boş olan kolonlar (EV Range, Power pack
# Nominal Capacity vb.) elendi; bu bilgiler zaten Fuel ve Specification summary
# kolonlarından okunabilir.
KEEP_COLS = [
    "Model",
    "Serie",
    "Company",
    "Body style",
    "Segment",
    "Production years",
    "Cylinders",
    "Displacement",
    "Power(HP)",
    "Torque(Nm)",
    "Fuel System",
    "Fuel",
    "Fuel capacity",
    "Top Speed",
    "Acceleration 0-62 Mph (0-100 kph)",
    "Drive Type",
    "Gearbox",
    "Combined mpg",
    "Unladen Weight",
    "Cargo Volume",
    "Specification summary",   # trim özetini içerir, çok zengin
    "Estimated_Price",
]

# Sadece bu kolonların veri setinde var olduklarını kontrol ederek al
keep_existing = [c for c in KEEP_COLS if c in df.columns]
df = df[keep_existing].copy()
print(f"[2/5] Kolon seçimi yapıldı → {len(df.columns)} kolon kaldı.")

# ─────────────────────────────────────────────
# 3. EKSİK DEĞERLERİ DOLDUR
# ─────────────────────────────────────────────
# - Sayısal sütunlar → "Bilinmiyor"
# - Metin sütunlar   → "Belirtilmemiş"
# (Hep str olarak tutuyoruz; embedding modeli için sayısal değer değil,
#  anlamlı metin daha iyi temsil sağlar.)
print("[3/5] Eksik değerler dolduruluyor...")

TEXT_COLS = [
    "Model", "Serie", "Company", "Body style", "Segment",
    "Production years", "Cylinders", "Fuel System", "Fuel",
    "Drive Type", "Gearbox", "Specification summary",
]
NUMERIC_COLS = [
    "Displacement", "Power(HP)", "Torque(Nm)", "Fuel capacity",
    "Top Speed", "Acceleration 0-62 Mph (0-100 kph)",
    "Combined mpg", "Unladen Weight", "Cargo Volume",
]

for col in TEXT_COLS:
    if col in df.columns:
        df[col] = df[col].fillna("Belirtilmemiş").astype(str).str.strip()

for col in NUMERIC_COLS:
    if col in df.columns:
        df[col] = df[col].fillna("Bilinmiyor").astype(str).str.strip()

# ─────────────────────────────────────────────
# 4. ESTIMATED_PRICE KOLONUNU TEMİZLE
# ─────────────────────────────────────────────
# Ham format: "$13,220 / ₺555,219"
# İstenen format: "13220 USD / 555219 TRY" (sayısal okunabilir)
print("[4/5] Estimated_Price temizleniyor...")

def clean_price(raw_price: str) -> str:
    """
    "$13,220 / ₺555,219"  →  "13,220 USD / 555,219 TRY"
    Bilin(mi)yor/nan durumlarını da karşılar.
    """
    if pd.isna(raw_price) or str(raw_price).strip().lower() in ("nan", ""):
        return "Fiyat Bilinmiyor"
    
    raw = str(raw_price).strip()
    
    # USD kısmını çek: $ işareti
    usd_match = re.search(r'\$([0-9,]+)', raw)
    # TRY kısmını çek: ₺ veya ₺
    try_match = re.search(r'[₺₺]([0-9,]+)', raw)
    
    usd_part = f"{usd_match.group(1)} USD" if usd_match else ""
    try_part = f"{try_match.group(1)} TRY" if try_match else ""
    
    if usd_part and try_part:
        return f"{usd_part} / {try_part}"
    elif usd_part:
        return usd_part
    elif try_part:
        return try_part
    else:
        # Hiç regex eşleşmedi, orijinali döndür
        return raw

if "Estimated_Price" in df.columns:
    df["Estimated_Price"] = df["Estimated_Price"].apply(clean_price)

# ─────────────────────────────────────────────
# 5. KAYDET
# ─────────────────────────────────────────────
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"[5/5] Temizlenmiş veri kaydedildi → '{OUTPUT_FILE}'")
print(f"      → {len(df):,} satır, {len(df.columns)} kolon")
print("\nİlk 2 satır önizleme:")
print(df.head(2).to_string())
print("\n✅ Adım 1 tamamlandı.")
