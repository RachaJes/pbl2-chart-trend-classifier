"""
app.py — Daily Chart Trend Classifier (Streamlit)
รัน:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.keras"
INFO_PATH = ROOT / "models" / "model_info.json"
SAMPLES = ROOT / "samples"
EVAL = ROOT / "outputs" / "evaluation"

CLASSES = ["Uptrend", "Sideway_Up", "Sideway", "Sideway_Down", "Downtrend"]
META = {
    "Uptrend":      ("trending_up", "#1a9850", "ขาขึ้นชัดเจน",
                     "ราคาเคลื่อนขึ้นต่อเนื่อง เส้นแนวโน้มชันขึ้นมาก (S ≥ 5 เท่าของ ATR) และราคาเกาะเส้นแนวโน้มดี (R² ≥ 0.65)"),
    "Sideway_Up":   ("north_east", "#7cb342", "Sideway เอนขึ้น",
                     "ราคาแกว่งตัวแต่ฐานค่อย ๆ ยกขึ้น ความชันบวกอ่อน ๆ (S ระหว่าง 1.5–3 เท่าของ ATR)"),
    "Sideway":      ("trending_flat", "#78909c", "Sideway ออกข้าง",
                     "ราคาแกว่งในกรอบแนวนอน ความชันใกล้ศูนย์ (|S| ≤ 0.75), ไม่มีทิศทาง (R² ≤ 0.25) และกรอบราคาแคบ (≤ 8 ATR)"),
    "Sideway_Down": ("south_east", "#f4844c", "Sideway เอนลง",
                     "ราคาแกว่งตัวแต่ค่อย ๆ ซึมลง ความชันลบอ่อน ๆ (S ระหว่าง −3 ถึง −1.5 เท่าของ ATR)"),
    "Downtrend":    ("trending_down", "#d73027", "ขาลงชัดเจน",
                     "ราคาเคลื่อนลงต่อเนื่อง เส้นแนวโน้มชันลงมาก (S ≤ −5 เท่าของ ATR) และราคาเกาะเส้นแนวโน้มดี (R² ≥ 0.65)"),
}

st.set_page_config(page_title="Daily Chart Trend Classifier", page_icon=":material/candlestick_chart:", layout="wide")


@st.cache_resource(show_spinner="กำลังโหลดโมเดล…")
def load_model():
    import keras
    return keras.models.load_model(MODEL_PATH, compile=False)


def load_info() -> dict:
    return json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}


def to_model_input(img: Image.Image) -> np.ndarray:
    """แปลงภาพให้ตรงกับตอนเทรน: RGB (ถ้ามีพื้นโปร่งใสให้วางบนพื้นขาว), 224x224, ค่า 0–255
    (Normalization ทำภายในโมเดลแล้ว)"""
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    return np.asarray(img, dtype="float32")[None, ...]


# ----------------------------------------------------------------------------- sidebar
info = load_info()
with st.sidebar:
    st.header(":material/info: เกี่ยวกับระบบ")
    st.write("จำแนกรูปแบบแนวโน้มของ **กราฟแท่งเทียนรายวัน (1D)** ประมาณ 40–60 แท่ง ออกเป็น 5 คลาส "
             "ด้วยโมเดล Deep Learning (CNN)")
    if info:
        st.markdown(f"**โมเดลที่ใช้:** {info.get('best_model', '-')}")
        st.markdown(f"**Test Accuracy:** {info.get('test_accuracy', 0)*100:.1f}%  \n"
                    f"**Test Macro F1:** {info.get('test_macro_f1', 0)*100:.1f}%")
    st.divider()
    st.subheader("ความหมายของแต่ละคลาส")
    for c in CLASSES:
        icon, _, th, desc = META[c]
        with st.expander(f"{c} — {th}", icon=f":material/{icon}:"):
            st.write(desc)
    st.caption("S = ความชันของเส้น Linear Regression ของราคาปิด × (จำนวนแท่ง−1) ÷ ATR เฉลี่ย")

# ----------------------------------------------------------------------------- header
st.markdown(
    "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,0,0'>"
    "<style>.msr{font-family:'Material Symbols Rounded';font-weight:normal;font-style:normal;line-height:1;"
    "display:inline-block;vertical-align:middle;-webkit-font-smoothing:antialiased;"
    "font-feature-settings:'liga';}</style>", unsafe_allow_html=True)


def micon(name: str, color: str = "inherit", size: int = 20) -> str:
    """ไอคอน Google Material Symbols (Rounded) สำหรับใช้ใน HTML"""
    return f"<span class='msr' style='font-size:{size}px;color:{color}'>{name}</span>"


st.title(":material/candlestick_chart: Daily Chart Trend Classifier")
st.markdown("อัปโหลดภาพกราฟแท่งเทียนรายวัน หรือกดเลือก **ภาพตัวอย่าง** ด้านล่าง แล้วระบบจะทำนายแนวโน้มหลัก "
            "พร้อมค่าความเชื่อมั่นของทั้ง 5 คลาส")
st.warning("**Disclaimer / Responsible AI:** ผลลัพธ์เป็นการจำแนก *รูปแบบภาพ* ของกราฟในอดีตด้วย AI "
           "เพื่อการศึกษาเท่านั้น **ไม่ใช่คำแนะนำการลงทุน** และไม่ได้พยากรณ์ราคาในอนาคต "
           "โมเดลอาจทำนายผิดได้ โดยเฉพาะกราฟที่อยู่รอยต่อระหว่างคลาส ผู้ใช้ควรตรวจสอบด้วยวิจารณญาณของตนเอง",
           icon=":material/gpp_maybe:")

if not MODEL_PATH.exists():
    st.error("ไม่พบไฟล์โมเดล `models/best_model.keras` — กรุณารัน `python src/02_train_and_evaluate.py` ก่อน")
    st.stop()

# ----------------------------------------------------------------------------- input
if "sample" not in st.session_state:
    st.session_state.sample = None

tab_up, tab_sample = st.tabs([":material/upload: อัปโหลดภาพ", ":material/photo_library: ภาพตัวอย่าง (Sample Charts)"])
with tab_up:
    up = st.file_uploader("เลือกไฟล์ภาพกราฟ (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])
    st.caption("ทิปส์: ได้ผลดีที่สุดกับกราฟพื้นขาว ไม่มีแกน/ตัวหนังสือ/อินดิเคเตอร์ ประมาณ 50 แท่ง "
               "(ลักษณะเดียวกับภาพตัวอย่าง) — ครอปให้เหลือเฉพาะบริเวณแท่งเทียนก่อนอัปโหลด")
    if up is not None:
        st.session_state.sample = None
with tab_sample:
    files = sorted(SAMPLES.glob("*.png"), key=lambda f: (CLASSES.index(f.stem.rsplit("_", 1)[0]), f.stem))
    st.caption("ภาพจาก **Test Set** (ไม่เคยใช้เทรน) ชื่อไฟล์คือ label จริงจากกฎการติดป้าย")
    cols = st.columns(5)
    for i, f in enumerate(files):
        with cols[i % 5]:
            st.image(str(f), width="stretch", caption=f.stem)
            if st.button("ทดสอบภาพนี้", key=f.name, width="stretch", icon=":material/play_arrow:"):
                st.session_state.sample = str(f)

img, src_name = None, None
if up is not None:
    img, src_name = Image.open(up), up.name
elif st.session_state.sample:
    img, src_name = Image.open(st.session_state.sample), Path(st.session_state.sample).name

# ----------------------------------------------------------------------------- predict
if img is None:
    st.info("อัปโหลดภาพ หรือกดปุ่ม “ทดสอบภาพนี้” ใต้ภาพตัวอย่าง เพื่อเริ่มทำนาย", icon=":material/touch_app:")
else:
    model = load_model()
    with st.spinner("กำลังวิเคราะห์ภาพ…"):
        prob = model.predict(to_model_input(img), verbose=0)[0]
    order = np.argsort(prob)[::-1]
    top, second = order[0], order[1]
    cls = CLASSES[top]
    icon, color, th, desc = META[cls]

    st.divider()
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.image(img, caption=src_name, width="stretch")
    with c2:
        st.markdown(f"<div style='padding:16px;border-radius:12px;border:2px solid {color};'>"
                    f"<div style='font-size:14px;opacity:.7'>เทรนด์หลักที่ทำนาย (Predicted Class)</div>"
                    f"<div style='font-size:34px;font-weight:700;color:{color};display:flex;align-items:center;gap:8px'>{micon(icon, color, 40)}{cls}</div>"
                    f"<div style='font-size:16px'>{th} — ความเชื่อมั่น <b>{prob[top]*100:.1f}%</b></div>"
                    f"<div style='font-size:13px;opacity:.75;margin-top:6px'>{desc}</div></div>",
                    unsafe_allow_html=True)
        st.write("")
        if prob[top] < 0.5 or prob[top] - prob[second] < 0.15:
            st.warning(f"ความเชื่อมั่นไม่สูง: กราฟนี้อาจอยู่รอยต่อระหว่าง **{CLASSES[top]}** กับ "
                       f"**{CLASSES[second]}** ({prob[second]*100:.1f}%) ควรพิจารณาร่วมกับข้อมูลอื่น",
                       icon=":material/warning:")
        st.markdown("**ค่าความเชื่อมั่นของทั้ง 5 คลาส (Prediction Confidence)**")
        for k, c in enumerate(CLASSES):
            st.markdown(f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                        f"<div style='width:140px;font-size:14px;display:flex;align-items:center;gap:6px'>{micon(META[c][0], META[c][1], 20)}{c}</div>"
                        f"<div style='flex:1;background:#eee;border-radius:6px;height:18px'>"
                        f"<div style='width:{prob[k]*100:.1f}%;background:{META[c][1]};height:18px;"
                        f"border-radius:6px'></div></div>"
                        f"<div style='width:56px;text-align:right;font-size:14px'>{prob[k]*100:.1f}%</div></div>",
                        unsafe_allow_html=True)
        st.download_button("ดาวน์โหลดผลลัพธ์ (CSV)",
                           pd.DataFrame({"class": CLASSES, "confidence": prob.round(4)}).to_csv(index=False),
                           file_name="prediction.csv", icon=":material/download:")

# ----------------------------------------------------------------------------- model card
st.divider()
with st.expander("ประสิทธิภาพของโมเดลบน Test Set และข้อจำกัด", icon=":material/analytics:"):
    cm = EVAL / "confusion_matrix_test.png"
    if cm.exists():
        a, b = st.columns(2)
        a.image(str(cm), caption="Confusion Matrix (Test Set)")
        rep = EVAL / "classification_report_test.csv"
        if rep.exists():
            b.dataframe(pd.read_csv(rep, index_col=0).round(3), width="stretch")
    st.markdown("""
- โมเดลเรียนจากภาพกราฟที่ **สร้างจากข้อมูลราคาจริงรายวัน** (หุ้นสหรัฐฯ, ETF, ดัชนี VIX, Bitcoin, ค่าเงิน) และติดป้ายด้วยกฎทางสถิติ (Linear Regression slope ÷ ATR และ R²) ไม่ใช่การตัดสินของผู้เชี่ยวชาญ
- ความผิดพลาดส่วนใหญ่เกิดกับ **คลาสข้างเคียง** เช่น Sideway_Up ↔ Uptrend เพราะเป็นความต่างเชิงระดับ (ความชันมาก/น้อย)
- ภาพจากแพลตฟอร์มเทรดจริง (พื้นดำ, มีแกน, เส้นกริด, อินดิเคเตอร์, จำนวนแท่งต่างกันมาก) ต่างจากภาพที่ใช้เทรน → ความแม่นยำอาจลดลง
- ระบบไม่เก็บภาพที่อัปโหลด ภาพถูกประมวลผลในหน่วยความจำเท่านั้น
""")
st.caption("PBL2 — AI Model and Application Development | Image Classification Project")
