# Haber Başlıklarında İroni / Kinaye (Sarcasm) Tespiti — Derin Öğrenme Dönem Projesi

İngilizce haber başlıklarında (*News Headlines Dataset for Sarcasm Detection v2*, N = 28.503 tekilleştirilmiş kayıt) **5 farklı derin öğrenme mimarisini** kontrollü, sızıntısız ve tekrar üretilebilir şekilde karşılaştıran, **Full Fine-Tuning vs LoRA (PEFT)** verimlilik analizini ve **çevrimdışı Gradio canlı demo** uygulamasını içeren uçtan uca dönem projesi.

## Proje Özeti ve Sonuçlar (Saklı Test Seti, N = 4.276)

| Model | Doğruluk (%) | Makro-F1 (%) | ROC-AUC (%) | Eğitilebilir Parametre | Eğitim (sn) | Tepe VRAM (MB) | Disk (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP (TF-IDF — Agresif Temizlik Ablasyonu) | 79.42 | 79.39 | — | 3.856.769 (%100) | — | — | — |
| **MLP (TF-IDF — İroni-Duyarlı)** | 86.39 | **86.37** | 93.84 | 3.856.769 (%100) | 15.28 | 97.14 | 15.26 |
| **BiLSTM** | 86.62 | **86.61** | 94.05 | 2.286.465 (%100) | 63.74 | 118.49 | 8.91 |
| **BiLSTM + Attention *(Özel Mimari)*** | 86.46 | **86.42** | 94.16 | 2.286.721 (%100) | 57.51 | 119.48 | 8.91 |
| **RoBERTa + LoRA *(r=8, α=16)*** | 91.65 | **91.57** | 98.01 | **887.042 (%0.71)** | 347.57 | 2300.82 | **6.79** |
| **RoBERTa Full FT** | **93.52** | **93.49** | **98.45** | 124.647.170 (%100) | 434.02 | 2461.89 | 478.91 |

**Öne Çıkan Bulgular:**
- **Ön İşleme Ablasyonu:** İroni tespitinde stopword ve noktalama işaretlerinin silinmemesi tek başına **`+6,97` Makro-F1 puanı** (%79,39 → %86,37) kazandırmıştır.
- **LoRA Verimliliği:** `RoBERTa + LoRA`, Full Fine-Tuning'e kıyasla **140× daha az eğitilebilir parametre (%0,71)** ve **70,5× daha küçük disk boyutu (6,79 MB vs 478,91 MB)** ile `%91,57` Makro-F1 ve `%98,01` ROC-AUC elde etmiş, üstelik daha az Yanlış Pozitif (`80 FP` vs `106 FP`) üretmiştir.

---

## Ekip ve Görev Dağılımı (3 Kişilik Grup)

| Ad-Soyad | Öğrenci No | Sorumluluk Alanı |
|---|---|---|
| **Mehmet Emin Durmuş** | `23120205010` | Veri analizi (EDA), temizleme, veri sızıntısı önlemi, veri bölme, MLP (+ ablasyon) ve BiLSTM deneyleri |
| **Selim Öztürk** | `23120205012` | Sıfırdan PyTorch BiLSTM+Attention katmanı, RoBERTa Full FT & LoRA (`peft`) eğitimi, kaynak/hata analizi |
| **Mehmet Efe Kayacık** | `23120205061` | Çevrimdışı Gradio canlı demo, Attention görselleştirme, GitHub dokümantasyonu, teknik rapor ve 10 slaytlık sunum |

---

## Klasör Yapısı

```text
sarcasm-detection/
├── README.md
├── requirements.txt
├── pytest.ini
├── data/
│   ├── raw/                   # Sarcasm_Headlines_Dataset_v2.json
│   └── splits/                # Sabitlenmiş %70/%15/%15 train/val/test CSV bölmeleri
├── src/
│   ├── config.py              # Sabit yollar, seed=42, MAX_SEQ_LEN=64
│   ├── data_prep.py           # İndirme, tekilleştirme, iki katmanlı ön işleme, EDA
│   ├── datasets.py            # Eğitim-seti-sınırlı Vocab ve PyTorch Dataset/collate
│   ├── models/
│   │   ├── mlp.py             # TF-IDF + PyTorch MLP
│   │   ├── bilstm.py          # Sıfırdan BiLSTM ve özel BiLSTM + Additive Self-Attention
│   │   └── transformer_utils.py # RoBERTa Full FT & LoRA kurulum ve çevrimdışı yükleyiciler
│   ├── train_baselines.py     # Ön işleme ablasyonu + MLP + BiLSTM + BiLSTM+Attention eğitimi
│   ├── train_transformers.py  # RoBERTa Full FT ve LoRA eğitimi (FP16, RTX 3060)
│   ├── evaluate.py            # 5 modelin saklı test değerlendirmesi, hata analizi ve 300 DPI grafikler
│   └── build_presentation.py  # 10 slaytlık presentation/sunum.pptx üretici
├── app/
│   └── demo.py                # Çevrimdışı 3 sekmeli Gradio canlı demo uygulaması
├── checkpoints/               # Yerel model ağırlıkları (LoRA adaptörü 6.79 MB)
├── results/
│   ├── metrics/               # Tüm ölçüm ve hata analizi JSON/CSV çıktıları
│   └── figures/               # 300 DPI yayın kalitesinde grafikler
├── docs/
│   └── teknik_rapor.pdf       # Final Türkçe teknik rapor (PDF)
├── presentation/
│   └── sunum.pptx             # 10 slaytlık final PowerPoint sunumu
└── tests/                     # Birim, entegrasyon, dokümantasyon ve sunum testleri
```

---

## Kurulum ve Yeniden Üretim Adımları

Tüm deneyler Windows 11, Python 3.11.5 ve NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM) üzerinde `seed=42` ile doğrulanmıştır.

### 1. Depoyu Klonlama, Sanal Ortam ve Bağımlılıklar
```powershell
git clone https://github.com/Stongef/haber-basliklarinda-ironi-tespiti.git
cd haber-basliklarinda-ironi-tespiti
python -m venv .venv
.\.venv\Scripts\pip.exe install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\pip.exe install -r requirements.txt
```

> **Not (Büyük Ağırlık Dosyaları):** GitHub'ın 100 MB tek dosya sınırı nedeniyle `checkpoints/roberta_base_cache/` ve `checkpoints/roberta_full_ft/model.safetensors` (`475,5 MB`) dosyaları `.gitignore` ile hariç tutulmuştur. Buna karşılık **6,79 MB'lık `RoBERTa + LoRA` adaptörü** ile sıfırdan eğitilen **MLP, BiLSTM ve BiLSTM + Attention** ağırlıkları doğrudan depoda yer almaktadır. RoBERTa Full FT ağırlığını yeniden üretmek için `python -m src.train_transformers` komutunu çalıştırmanız yeterlidir.

### 2. Uçtan Uca Yeniden Üretim
```powershell
# 1) Veri indirme, veri sızıntısı temizliği, iki katmanlı ön işleme ve %70/%15/%15 bölme
.\.venv\Scripts\python.exe -m src.data_prep

# 2) Ön işleme ablasyonu + MLP + BiLSTM + özel BiLSTM+Attention eğitimi
.\.venv\Scripts\python.exe -m src.train_baselines

# 3) RoBERTa-base önbellekleme + Full FT ve LoRA eğitimi
.\.venv\Scripts\python.exe -m src.train_transformers --download-only
.\.venv\Scripts\python.exe -m src.train_transformers

# 4) Saklı test değerlendirmesi, hata analizi ve 300 DPI grafiklerin üretimi
.\.venv\Scripts\python.exe -m src.evaluate

# 5) 10 slaytlık PowerPoint sunumunun üretimi
.\.venv\Scripts\python.exe -m src.build_presentation
```

### 3. Çevrimdışı Canlı Demoyu Başlatma
```powershell
.\.venv\Scripts\python.exe -m app.demo
```
Uygulama varsayılan olarak `http://127.0.0.1:7860` adresinde başlar (Windows'ta 7860 portu rezerve edilmişse otomatik olarak boş bir porta geçer veya `--port 8505` ile özel port verilebilir). Demo, yerel `checkpoints/` klasöründen internet bağlantısı olmadan çalışır.

### 4. Test Paketini Çalıştırma
```powershell
.\.venv\Scripts\pytest.exe tests/ -v
```

---

## Dokümantasyon ve Sunum
- **Teknik Rapor (PDF):** [docs/teknik_rapor.pdf](docs/teknik_rapor.pdf)
- **Final Sunum (10 Slayt):** [presentation/sunum.pptx](presentation/sunum.pptx)
