"""
02_train_and_evaluate.py
=========================
เทรนและประเมินผล 2 สถาปัตยกรรม (+ การทดลองปรับ Hyperparameters) สำหรับจำแนกกราฟแท่งเทียน 5 คลาส

การทดลอง (EXPERIMENTS)
  B1  Baseline CNN       lr=1e-3  dropout=0.3
  B2  Baseline CNN       lr=3e-4  dropout=0.5            (ปรับ HP)
  T1  MobileNetV2 (TL)   head lr=1e-3 -> fine-tune top 30 layers lr=1e-5
  T2  MobileNetV2 (TL)   head lr=1e-3 -> fine-tune top 60 layers lr=1e-4, dropout=0.4   (ปรับ HP)

เลือกโมเดลที่ดีที่สุดจาก "Validation Accuracy" เท่านั้น แล้วรายงานผลขั้นสุดท้ายบน Test Set
ผลลัพธ์ทั้งหมดบันทึกใน outputs/ และโมเดลที่ใช้กับเว็บแอปบันทึกที่ models/best_model.keras

ตัวอย่างการรัน
    python src/02_train_and_evaluate.py                 # รันทุกการทดลอง
    python src/02_train_and_evaluate.py --only T1 B1    # เลือกบางการทดลอง
    python src/02_train_and_evaluate.py --quick         # ทดสอบท่อการทำงาน (epoch น้อย)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CLASSES = ["Uptrend", "Sideway_Up", "Sideway", "Sideway_Down", "Downtrend"]
IMG = 224
BATCH = 32
SEED = 42

EXPERIMENTS = {
    "B1": dict(kind="baseline", name="Baseline CNN (lr=1e-3, dropout=0.3)", lr=1e-3, dropout=0.3, epochs=30),
    "B2": dict(kind="baseline", name="Baseline CNN (lr=3e-4, dropout=0.5)", lr=3e-4, dropout=0.5, epochs=30),
    "T1": dict(kind="transfer", name="MobileNetV2 TL (FT top30, lr=1e-5)", lr=1e-3, dropout=0.2,
               head_epochs=10, ft_epochs=15, ft_layers=30, ft_lr=1e-5),
    "T2": dict(kind="transfer", name="MobileNetV2 TL (FT top60, lr=1e-4, dropout=0.4)", lr=1e-3, dropout=0.4,
               head_epochs=10, ft_epochs=15, ft_layers=60, ft_lr=1e-4),
}


# =============================================================================
# Data
# =============================================================================
def load_split(meta: pd.DataFrame, split: str):
    d = meta[meta["split"] == split].reset_index(drop=True)
    x = np.stack([np.asarray(Image.open(ROOT / p).convert("RGB").resize((IMG, IMG))) for p in d["filepath"]])
    y = d["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return x.astype("uint8"), y.astype("int32"), d


# Data Augmentation: ซูมเล็กน้อย, เลื่อนตำแหน่งเล็กน้อย, ปรับความสว่างเล็กน้อย
# *** ไม่มี Horizontal/Vertical Flip *** เพราะจะกลับทิศทางของเทรนด์ (ขึ้น <-> ลง) ทำให้ label ผิดความหมาย
# วางเป็นชั้นแรกของโมเดล: Keras เปิดใช้งานเฉพาะตอน model.fit (training=True) กับข้อมูล Train เท่านั้น
# ตอน validate / evaluate / predict (Validation, Test, เว็บแอป) ชั้นนี้จะส่งภาพผ่านโดยไม่เปลี่ยนแปลง
def make_augmenter():
    return keras.Sequential([
        layers.RandomZoom(height_factor=(-0.05, 0.05), fill_mode="constant", fill_value=255.0),
        layers.RandomTranslation(0.03, 0.03, fill_mode="constant", fill_value=255.0),
        layers.RandomBrightness(0.08, value_range=(0, 255)),
    ], name="augmentation")


augmenter = keras.Sequential([
    layers.RandomZoom(height_factor=(-0.05, 0.05), fill_mode="constant", fill_value=255.0),
    layers.RandomTranslation(0.03, 0.03, fill_mode="constant", fill_value=255.0),
    layers.RandomBrightness(0.08, value_range=(0, 255)),
], name="augmentation")


def make_ds(x, y, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH).map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# =============================================================================
# Models  (Normalization อยู่ "ในโมเดล" -> เว็บแอปส่งภาพ RGB 0–255 ขนาด 224x224 ได้เลย)
# =============================================================================
def build_baseline(dropout: float) -> keras.Model:
    inp = keras.Input((IMG, IMG, 3), name="image")
    x = make_augmenter()(inp)                                            # Augmentation (train only)
    x = layers.Rescaling(1.0 / 255, name="normalize_0_1")(x)          # Normalization -> [0,1]
    for i, f in enumerate([32, 64, 128, 256], 1):                        # 4 Conv blocks
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        # momentum=0.9: ให้ค่าเฉลี่ย BN (ใช้ตอน validate/test) ปรับตัวเร็วขึ้น เพราะ 1 epoch มีเพียง 44 steps
        x = layers.BatchNormalization(momentum=0.9, name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(len(CLASSES), activation="softmax", name="softmax")(x)
    return keras.Model(inp, out, name="baseline_cnn")


def build_transfer(dropout: float):
    inp = keras.Input((IMG, IMG, 3), name="image")
    # MobileNetV2 preprocess_input: [0,255] -> [-1,1]
    x = make_augmenter()(inp)                                            # Augmentation (train only)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(x)
    base = keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)       # BN ของ base อยู่ใน inference mode ตลอด (สำคัญตอน fine-tune)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    out = layers.Dense(len(CLASSES), activation="softmax", name="softmax")(x)
    return keras.Model(inp, out, name="mobilenetv2_tl"), base


def callbacks(patience=6, start_from_epoch=0):
    return [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=patience, restore_best_weights=True,
                                      mode="max", start_from_epoch=start_from_epoch),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=0),
    ]


def merge_hist(*hs):
    out = {}
    for h in hs:
        for k, v in h.history.items():
            out.setdefault(k, []).extend(v)
    return out


def run_experiment(key, cfg, ds_tr, ds_va, quick=False):
    keras.utils.set_random_seed(SEED)
    t0 = time.time()
    if cfg["kind"] == "baseline":
        model = build_baseline(cfg["dropout"])
        model.compile(keras.optimizers.Adam(cfg["lr"]), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        ep = 2 if quick else cfg["epochs"]
        h = model.fit(ds_tr, validation_data=ds_va, epochs=ep, callbacks=callbacks(6, start_from_epoch=5), verbose=2)
        hist, ft_start = h.history, None
    else:
        model, base = build_transfer(cfg["dropout"])
        # Phase 1: แช่แข็ง base เทรนเฉพาะ classification head
        model.compile(keras.optimizers.Adam(cfg["lr"]), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h1 = model.fit(ds_tr, validation_data=ds_va, epochs=1 if quick else cfg["head_epochs"],
                       callbacks=callbacks(4), verbose=2)
        ft_start = len(h1.history["loss"])
        # Phase 2: Fine-tune ชั้นบนสุด N ชั้น ด้วย learning rate ต่ำลง (BatchNorm ยังแช่แข็ง)
        base.trainable = True
        for lyr in base.layers[:-cfg["ft_layers"]]:
            lyr.trainable = False
        for lyr in base.layers:
            if isinstance(lyr, layers.BatchNormalization):
                lyr.trainable = False
        model.compile(keras.optimizers.Adam(cfg["ft_lr"]), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(ds_tr, validation_data=ds_va, epochs=ft_start + (1 if quick else cfg["ft_epochs"]),
                       initial_epoch=ft_start, callbacks=callbacks(), verbose=2)
        hist = merge_hist(h1, h2)
    train_time = time.time() - t0
    return model, hist, ft_start, train_time


# =============================================================================
# Plots
# =============================================================================
def plot_curves(hist, title, path, ft_start=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(hist["loss"]) + 1)
    ax[0].plot(ep, hist["loss"], label="train"); ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[1].plot(ep, hist["accuracy"], label="train"); ax[1].plot(ep, hist["val_accuracy"], label="validation")
    for a, t in zip(ax, ["Loss", "Accuracy"]):
        if ft_start:
            a.axvline(ft_start + 0.5, color="gray", ls="--", lw=1)
            a.text(ft_start + 0.7, a.get_ylim()[1] * 0.95, "fine-tune starts", fontsize=8, color="gray", va="top")
        a.set_title(f"{title} — {t}", fontsize=10); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_comparison(histories, path):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for (key, name), h in histories.items():
        ep = np.arange(1, len(h["loss"]) + 1)
        ln, = ax[0, 0].plot(ep, h["loss"], label=f"{key}")
        ax[0, 1].plot(ep, h["val_loss"], color=ln.get_color(), label=f"{key}")
        ax[1, 0].plot(ep, h["accuracy"], color=ln.get_color(), label=f"{key}")
        ax[1, 1].plot(ep, h["val_accuracy"], color=ln.get_color(), label=f"{key}")
    for a, t in zip(ax.flat, ["Training Loss", "Validation Loss", "Training Accuracy", "Validation Accuracy"]):
        a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.suptitle("Baseline CNN vs Transfer Learning — all experiments")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_cm(cm, path, title, normalize=False):
    fig, ax = plt.subplots(figsize=(7, 6))
    data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalize else cm
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title(title)
    thr = data.max() / 2
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            txt = f"{data[i, j]:.2f}" if normalize else f"{int(data[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if data[i, j] > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# =============================================================================
def evaluate(model, x, y):
    prob = model.predict(x, batch_size=64, verbose=0)
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return prob, pred, {"acc": accuracy_score(y, pred), "macro_precision": p, "macro_recall": r, "macro_f1": f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="ไม่เทรนใหม่ ใช้โมเดล/ผลที่บันทึกไว้ใน outputs/models สร้างตารางและประเมินผลอีกครั้ง")
    args = ap.parse_args()

    for d in ["models", "curves", "evaluation", "error_analysis"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(ROOT / "data" / "metadata.csv")
    x_tr, y_tr, _ = load_split(meta, "train")
    x_va, y_va, _ = load_split(meta, "val")
    x_te, y_te, m_te = load_split(meta, "test")
    print(f"train {x_tr.shape} val {x_va.shape} test {x_te.shape}")
    ds_tr, ds_va = make_ds(x_tr, y_tr, True), make_ds(x_va, y_va, False)

    # เก็บภาพตัวอย่าง augmentation เพื่อแสดงในรายงาน
    keras.utils.set_random_seed(SEED)
    fig, axs = plt.subplots(2, 4, figsize=(10, 5))
    src = tf.cast(x_tr[:2], tf.float32)
    for i in range(2):
        axs[i, 0].imshow(x_tr[i]); axs[i, 0].set_title("original", fontsize=9)
        for j in range(1, 4):
            axs[i, j].imshow(np.clip(augmenter(src, training=True)[i].numpy(), 0, 255).astype("uint8"))
            axs[i, j].set_title(f"augmented #{j}", fontsize=9)
    for a in axs.flat:
        a.axis("off")
    fig.suptitle("Train-only augmentation: zoom ±5%, shift ±3%, brightness ±8% (no flips)")
    fig.tight_layout(); fig.savefig(OUT / "evaluation" / "augmentation_examples.png", dpi=150); plt.close(fig)

    results_path = OUT / "experiments_comparison.csv"
    histories = {}
    hist_dir = OUT / "curves"
    rows = []
    for key in ([] if args.eval_only else args.only):
        cfg = EXPERIMENTS[key]
        print(f"\n===== {key}: {cfg['name']} =====")
        model, hist, ft_start, tt = run_experiment(key, cfg, ds_tr, ds_va, args.quick)
        model.save(OUT / "models" / f"{key}.keras")
        with open(OUT / "models" / f"{key}_summary.txt", "w") as fh:
            model.summary(print_fn=lambda s, **k: fh.write(s + "\n"), expand_nested=False)
        json.dump({"hist": hist, "ft_start": ft_start}, open(hist_dir / f"{key}_history.json", "w"))
        plot_curves(hist, f"{key} {cfg['name']}", hist_dir / f"{key}_curves.png", ft_start)
        _, _, va = evaluate(model, x_va, y_va)
        _, _, te = evaluate(model, x_te, y_te)
        rows.append({
            "key": key, "model": cfg["name"], "type": cfg["kind"],
            "params_total": model.count_params(),
            "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
            "learning_rate": cfg["lr"] if cfg["kind"] == "baseline" else f"{cfg['lr']} -> {cfg['ft_lr']}",
            "dropout": cfg["dropout"], "epochs_run": len(hist["loss"]),
            "train_time_min": round(tt / 60, 1),
            "best_val_acc": round(va["acc"], 4), "val_macro_f1": round(va["macro_f1"], 4),
            "test_acc": round(te["acc"], 4), "test_macro_f1": round(te["macro_f1"], 4),
        })
        print(rows[-1])
        # บันทึกผลรายการทดลองทันที (ถ้าเครื่องดับกลางทาง ผลการทดลองก่อนหน้าไม่หาย)
        json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in rows[-1].items()},
                  open(OUT / "models" / f"{key}_result.json", "w"), indent=2, ensure_ascii=False)
        keras.backend.clear_session()

    # รวมผลทุกการทดลองที่มีอยู่ (รวมที่รันในครั้งก่อน)
    res = pd.DataFrame([json.load(open(p)) for p in sorted((OUT / "models").glob("*_result.json"))])
    res = res.sort_values("key").reset_index(drop=True)
    res.to_csv(results_path, index=False)
    (OUT / "experiments_comparison.md").write_text(res.to_markdown(index=False))
    print("\n", res.to_string(index=False))

    for key in res["key"]:
        p = hist_dir / f"{key}_history.json"
        if p.exists():
            histories[(key, EXPERIMENTS[key]["name"])] = json.load(open(p))["hist"]
    plot_comparison(histories, OUT / "curves" / "training_curves_comparison.png")

    # ----------------- เลือกโมเดลที่ดีที่สุดจาก Validation -----------------
    best = res.sort_values(["best_val_acc", "val_macro_f1"], ascending=False).iloc[0]
    print(f"\nBest model (by validation accuracy): {best['key']} — {best['model']}")
    model = keras.models.load_model(OUT / "models" / f"{best['key']}.keras")
    prob, pred, te = evaluate(model, x_te, y_te)

    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(OUT / "models" / f"{best['key']}.keras", ROOT / "models" / "best_model.keras")
    json.dump({"classes": CLASSES, "img_size": IMG, "best_key": best["key"], "best_model": best["model"],
               "test_accuracy": round(te["acc"], 4), "test_macro_f1": round(te["macro_f1"], 4),
               "input": "RGB uint8/float 0-255, 224x224 (normalization is inside the model)"},
              open(ROOT / "models" / "model_info.json", "w"), indent=2, ensure_ascii=False)

    # ----------------- Test metrics -----------------
    ev = OUT / "evaluation"
    rep = classification_report(y_te, pred, target_names=CLASSES, digits=4, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(ev / "classification_report_test.csv")
    txt = classification_report(y_te, pred, target_names=CLASSES, digits=4, zero_division=0)
    (ev / "classification_report_test.txt").write_text(f"Best model: {best['key']} — {best['model']}\n\n{txt}")
    print(txt)
    cm = confusion_matrix(y_te, pred, labels=range(len(CLASSES)))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(ev / "confusion_matrix_test.csv")
    plot_cm(cm, ev / "confusion_matrix_test.png", f"Confusion Matrix (Test) — {best['key']}")
    plot_cm(cm, ev / "confusion_matrix_test_normalized.png", f"Normalized Confusion Matrix (Test) — {best['key']}",
            normalize=True)

    # Confusion matrix ของโมเดล baseline ที่ดีที่สุด (เพื่อเปรียบเทียบในรายงาน)
    other_type = "baseline" if best["type"] == "transfer" else "transfer"
    other = res[res["type"] == other_type].sort_values("best_val_acc", ascending=False)
    if len(other):
        ok = other.iloc[0]["key"]
        m2 = keras.models.load_model(OUT / "models" / f"{ok}.keras")
        _, pred2, _ = evaluate(m2, x_te, y_te)
        plot_cm(confusion_matrix(y_te, pred2, labels=range(len(CLASSES))), ev / f"confusion_matrix_test_{ok}.png",
                f"Confusion Matrix (Test) — {ok}")

    # ระยะห่างของความผิดพลาดตามลำดับคลาส (ordinal): ผิดคลาสข้างเคียง vs ผิดข้ามทิศ
    dist = np.abs(pred - y_te)
    err = dist[dist > 0]
    ordinal = {
        "n_test": int(len(y_te)), "n_errors": int(len(err)),
        "errors_adjacent_class(|d|=1)": int((err == 1).sum()),
        "errors_2_steps(|d|=2)": int((err == 2).sum()),
        "errors_3plus_steps(|d|>=3)": int((err >= 3).sum()),
        "opposite_direction_errors(Up*<->Down*)": int(sum(
            1 for t, p in zip(y_te, pred) if (t in (0, 1) and p in (3, 4)) or (t in (3, 4) and p in (0, 1)))),
        "accuracy_within_one_class": round(float((dist <= 1).mean()), 4),
    }
    json.dump(ordinal, open(ev / "error_distance_summary.json", "w"), indent=2)
    print(ordinal)

    # ----------------- Error analysis -----------------
    ea = OUT / "error_analysis"
    shutil.rmtree(ea, ignore_errors=True); ea.mkdir()
    wrong = np.where(pred != y_te)[0]
    conf = prob[np.arange(len(pred)), pred]
    rows = []
    for i in wrong:
        r = m_te.iloc[i]
        rows.append({"image": r["filepath"], "asset": r["asset"], "start_date": r["start_date"],
                     "end_date": r["end_date"], "true": CLASSES[y_te[i]], "pred": CLASSES[pred[i]],
                     "confidence": round(float(conf[i]), 4), "S_slope_norm": round(r["slope_norm_atr"], 2),
                     "r2": round(r["r2"], 3), "range_atr": round(r["range_atr"], 2),
                     **{f"p_{c}": round(float(prob[i, k]), 4) for k, c in enumerate(CLASSES)}})
    wdf = pd.DataFrame(rows).sort_values("confidence", ascending=False)
    wdf.to_csv(ea / "misclassified_test.csv", index=False)
    pd.crosstab(wdf["true"], wdf["pred"]).to_csv(ea / "error_pairs.csv")
    # เลือก 10 ภาพ: ภาพที่มั่นใจผิดมากที่สุด 5 ภาพ + ภาพที่ใกล้เส้นแบ่ง (confidence ต่ำ) 5 ภาพ
    pick = pd.concat([wdf.head(5), wdf.tail(5)]).drop_duplicates("image")
    fig, axs = plt.subplots(2, 5, figsize=(16, 7.5))
    for a in axs.flat:
        a.axis("off")
    for k, (a, (_, r)) in enumerate(zip(axs.flat, pick.iterrows()), 1):
        im = Image.open(ROOT / r["image"])
        a.imshow(im)
        a.set_title(f"True: {r['true']}\nPred: {r['pred']} ({r['confidence']*100:.1f}%)\n"
                    f"{r['asset']} S={r['S_slope_norm']} R²={r['r2']}", fontsize=8)
        im.save(ea / f"{k:02d}_true-{r['true']}_pred-{r['pred']}_{r['confidence']*100:.0f}pct.png")
    fig.suptitle(f"Misclassified test images — {best['key']} (top: most confident errors, bottom: borderline)")
    fig.tight_layout(); fig.savefig(ea / "misclassified_grid.png", dpi=150); plt.close(fig)
    print(f"Saved {len(pick)} error-analysis images. Total test errors: {len(wdf)}")


if __name__ == "__main__":
    main()
