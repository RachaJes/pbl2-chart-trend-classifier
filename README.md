# 📈 Daily Chart Trend Classifier (PBL2 — Image Classification)

จำแนกภาพ **กราฟแท่งเทียนรายวัน (1D)** ขนาด 50 แท่ง ออกเป็น 5 คลาส
`Uptrend` · `Sideway_Up` · `Sideway` · `Sideway_Down` · `Downtrend`
ด้วย **Baseline CNN** เทียบกับ **Transfer Learning (MobileNetV2 + Fine-tuning)** และให้บริการผ่านเว็บแอป **Streamlit**

> 🌐 **Live app:** https://rachajes-pbl2-chart-trend-classifier-app-smdtjo.streamlit.app

> ⚠️ โปรเจกต์นี้เพื่อการศึกษาเท่านั้น ไม่ใช่คำแนะนำการลงทุน

---

## 1. โครงสร้างโปรเจกต์

```
pbl2/
├── app.py                         # เว็บแอป Streamlit
├── requirements.txt
├── README.md                      # ไฟล์นี้
├── REPORT_SUMMARY.md              # สรุปเนื้อหาสำหรับเขียนรายงาน
├── src/
│   ├── 01_generate_dataset.py     # ดึงข้อมูล → sliding window → ติดป้าย → แบ่ง split → วาดภาพ
│   └── 02_train_and_evaluate.py   # เทรน 4 การทดลอง, เปรียบเทียบ, ประเมิน Test, error analysis
├── data/
│   ├── raw/                       # ราคา OHLC จริง (โหมด offline)
│   ├── images/{train,val,test}/{class}/*.png   # 2,000 ภาพ 224x224
│   ├── metadata.csv               # asset, ช่วงวันที่, S, R², range/ATR, label, split, path ของทุกภาพ
│   └── all_windows_features.csv   # ทุกหน้าต่าง (รวมที่ถูกตัดทิ้ง) เพื่อพิสูจน์กฎการติดป้าย
├── models/
│   ├── best_model.keras           # โมเดลที่เว็บแอปใช้ (เลือกจาก validation accuracy)
│   └── model_info.json
├── samples/                       # ภาพตัวอย่างจาก Test Set สำหรับกดทดสอบในเว็บ
└── outputs/
    ├── dataset/                   # การกระจายคลาส, scatter ของกฎ, ภาพตัวอย่างแต่ละคลาส
    ├── curves/                    # Training vs Validation Loss/Accuracy ทุกการทดลอง
    ├── models/                    # โมเดลทุกการทดลอง + model summary
    ├── evaluation/                # classification report, confusion matrix, augmentation examples
    ├── error_analysis/            # ภาพที่ทายผิด + CSV รายละเอียด
    └── experiments_comparison.csv / .md
```

## 2. ติดตั้ง

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
> Mac (Apple Silicon): เปลี่ยน `tensorflow-cpu` เป็น `tensorflow` ใน requirements.txt

## 3. รันโค้ด (ตามลำดับ)

```bash
# 1) สร้าง Dataset (ค่าเริ่มต้น --source auto: ลอง yfinance ก่อน ถ้าไม่ได้ใช้ data/raw/)
python src/01_generate_dataset.py
#    บังคับใช้ข้อมูล offline ที่ใช้ในรายงาน (ผลลัพธ์ทำซ้ำได้)
python src/01_generate_dataset.py --source offline
#    หรือดึงสด 20+ สินทรัพย์จาก Yahoo Finance
python src/01_generate_dataset.py --source yfinance --start 2005-01-01 --end 2025-12-31

# 2) เทรน + ประเมินผล (CPU ใช้เวลาราว 1–1.5 ชั่วโมง, GPU/Colab ไม่กี่นาที)
python src/02_train_and_evaluate.py
python src/02_train_and_evaluate.py --only T1 T2     # รันเฉพาะบางการทดลอง
python src/02_train_and_evaluate.py --quick          # ทดสอบว่าโค้ดรันได้ (2 epoch)

# 3) เปิดเว็บแอป
streamlit run app.py
```

> หมายเหตุ: ผลในรายงานมาจาก `--source offline` (seed = 42) ถ้าเปลี่ยนเป็น yfinance ตัวเลขจะเปลี่ยน ต้องรันขั้นที่ 2 ใหม่และอัปเดตรายงาน

## 4. Deploy ขึ้นลิงก์สาธารณะ (Streamlit Community Cloud — ฟรี)

1. สร้าง repository บน GitHub (Public) แล้วอัปโหลดทั้งโฟลเดอร์ (ไฟล์ใหญ่สุดคือโมเดล ~25 MB ไม่เกินลิมิต 100 MB ของ GitHub)
   ```bash
   git init && git add . && git commit -m "PBL2 trend classifier"
   git branch -M main
   git remote add origin https://github.com/<username>/<repo>.git
   git push -u origin main
   ```
   ต้องมีอย่างน้อย: `app.py`, `requirements.txt`, `models/best_model.keras`, `models/model_info.json`, `samples/`, `outputs/evaluation/`
2. ไปที่ <https://share.streamlit.io> → ล็อกอินด้วย GitHub → **Create app** → **Deploy a public app from GitHub**
3. เลือก Repository / Branch `main` / Main file path `app.py`
4. **Advanced settings → Python version** ใช้ค่าเริ่มต้นได้ (ทดสอบแล้วบน 3.13 และ 3.14) → **Deploy**
5. รอติดตั้งแพ็กเกจ (ครั้งแรก ~3–5 นาที) จะได้ลิงก์ `https://<ชื่อแอป>.streamlit.app` สำหรับแนบในรายงาน

ทางเลือกอื่น: **Hugging Face Spaces** (สร้าง Space แบบ Docker → เลือก template Streamlit แล้วอัปโหลดไฟล์ชุดเดียวกัน) หรือ **Render** (Web Service, Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`)

## 5. ที่มาของข้อมูล เครื่องมือ และโมเดล

| ประเภท | รายการ | ที่มา |
|---|---|---|
| ราคาหุ้น AAPL, GOOG, INTC, SPY (Yahoo Finance) | `data/raw/yahoofinance-*.csv` | GitHub: matplotlib/mplfinance — `examples/data/` |
| ราคาหุ้น NVDA, ORCL, YHOO (Yahoo Finance) | `data/raw/*-19xx-20xx.txt` | GitHub: mementum/backtrader — `datas/` |
| ดัชนี VIX รายวัน (CBOE) | `data/raw/vix-daily.csv` | GitHub: datasets/finance-vix |
| Bitcoin/USD รายชั่วโมง → รวมเป็นรายวัน | `data/raw/btc-hourly.csv` | GitHub: bukosabino/ta — `test/data/datas.csv` |
| EUR/USD รายชั่วโมง → รวมเป็นรายวัน | `data/raw/eurusd-hourly.csv` | GitHub: kernc/backtesting.py — `backtesting/test/EURUSD.csv` |
| JPY/USD รายวัน (Barchart) | `data/raw/jpyusd_barchartdotcom.csv` | GitHub: matplotlib/mplfinance — `examples/data/` |
| ดึงสด (ทางเลือก) | 21 tickers ใน `YF_TICKERS` | Yahoo Finance ผ่านไลบรารี `yfinance` |
| Pre-trained model | MobileNetV2 (ImageNet weights) | `keras.applications` (Sandler et al., 2018) |
| Frameworks | TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Pillow, Streamlit | PyPI |
