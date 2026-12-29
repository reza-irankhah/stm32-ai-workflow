#!/usr/bin/env python3
"""
train_fan_model.py - train the small fan network on the recordings of record_fan.py.

The input is the accelerometer of the Discovery: 1024 samples x 3 axes (0.6 s).
The firmware must prepare it in the same way:
    x = (counts * 0.06 mg - mean of the window) / 50, for each axis

  test on a mounting the network has not seen:
    python train_fan_model.py --work ... --train 1 --test 2
  final model, trained on everything that is listed:
    python train_fan_model.py --work ... --train 1,2 --out ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np  # noqa: E402

N, SCALE_MG = 1024, 50.0
CLASSES = ["fan_normal", "fan_unbalanced", "fan_outlet_blocked"]


def load(work: Path, mountings: list[str]):
    rows = [r for r in csv.DictReader(open(work / "fan_recordings.csv", encoding="utf-8"))
            if r["mounting"] in mountings and r["quality"] == "PASS" and r["label"] in CLASSES]
    return [(r, np.loadtxt(work / "data" / r["file"], delimiter=",", skiprows=1) * 1000) for r in rows]


def windows(recs, hop: int):
    x, y, rec = [], [], []
    for i, (r, g) in enumerate(recs):
        for k in range(0, len(g) - N + 1, hop):
            w = g[k:k + N]
            x.append((w - w.mean(0)) / SCALE_MG)
            y.append(CLASSES.index(r["label"]))
            rec.append(i)
    return np.array(x, "float32"), np.array(y), np.array(rec)


def build():
    import keras
    from keras import layers as L
    i = keras.Input((N, 3), name="accel")
    x = L.Conv1D(8, 16, strides=4, activation="relu", padding="same")(i)
    x = L.MaxPooling1D(2)(x)
    x = L.Conv1D(16, 8, strides=2, activation="relu", padding="same")(x)
    x = L.MaxPooling1D(2)(x)
    x = L.Conv1D(24, 5, activation="relu", padding="same")(x)
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dropout(0.2)(x)
    return keras.Model(i, L.Dense(3, activation="softmax", name="state")(x), name="fan_cnn")


def train(recs, seed: int, epochs: int):
    import keras
    x, y, _ = windows(recs, 512)
    keras.utils.set_random_seed(seed)
    m = build()
    steps = epochs * int(np.ceil(len(x) / 64))
    m.compile(keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(4e-3, steps)),
              "sparse_categorical_crossentropy")
    m.fit(x, y, epochs=epochs, batch_size=64, verbose=0)
    return m


def evaluate(predict, recs):
    x, y, rec = windows(recs, N)
    p = predict(x)
    pred = p.argmax(1)
    vote = np.array([p[rec == i].mean(0).argmax() for i in range(len(recs))])
    truth = np.array([CLASSES.index(r["label"]) for r, _ in recs])
    cm = [[int(((y == a) & (pred == b)).sum()) for b in range(3)] for a in range(3)]
    wrong = [f"{recs[i][0]['label']} {recs[i][0]['pwm_percent']} %" for i in np.flatnonzero(vote != truth)]
    return {"window_accuracy": round(float((pred == y).mean()), 3), "confusion": cm,
            "recordings_correct": f"{int((vote == truth).sum())} of {len(recs)}", "wrong_recordings": wrong}


def export(model, out: Path, info: dict, recs) -> dict:
    """Save Keras, tflite and json. Fails if the tflite file does not give the same numbers."""
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "fan_cnn.keras")
    f = tf.function(lambda x: model(x, training=False), input_signature=[tf.TensorSpec((1, N, 3), tf.float32)])
    frozen = convert_variables_to_constants_v2(f.get_concrete_function())   # weights go into the file
    (out / "fan_cnn.tflite").write_bytes(tf.lite.TFLiteConverter.from_concrete_functions([frozen]).convert())
    x, _, _ = windows(recs, 4 * N)
    diff = float(np.max(np.abs(tflite_predict(out / "fan_cnn.tflite", x) - model.predict(x, verbose=0))))
    if not diff < 1e-3:                  # also true for NaN
        raise RuntimeError(f"the tflite model does not match Keras (difference {diff})")
    info = {"classes": CLASSES, "window": N, "axes": 3, "scale_mg": SCALE_MG, "mg_per_count": 0.06, **info,
            "parameters": model.count_params(), "largest_tflite_difference": diff}
    (out / "fan_cnn.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def tflite_predict(path: Path, x):
    import tensorflow as tf
    it = tf.lite.Interpreter(str(path))
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    res = []
    for w in x:
        it.set_tensor(i, w[None])
        it.invoke()
        res.append(it.get_tensor(o)[0].copy())
    return np.array(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--train", required=True, help="mounting numbers, for example 1,2")
    ap.add_argument("--test", help="mounting numbers that are not in --train")
    ap.add_argument("--seeds", type=int, default=3, help="number of trainings for --test")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", type=Path, help="save the model here (first seed)")
    a = ap.parse_args()
    tr = load(a.work, a.train.split(","))
    print(f"{len(tr)} training recordings, mounting {a.train}")
    te = None
    if a.test:
        if set(a.test.split(",")) & set(a.train.split(",")):
            raise SystemExit("ERROR: a mounting is in both --train and --test")
        te = load(a.work, a.test.split(","))
        print(f"{len(te)} test recordings, mounting {a.test}")
    first, results = None, []
    for s in range(a.seeds if te else 1):
        m = train(tr, s, a.epochs)
        first = first or m
        if te:
            results.append(evaluate(lambda x: m.predict(x, verbose=0), te))
            print(f"seed {s}: {json.dumps(results[-1])}", flush=True)
    if results:
        acc = [r["window_accuracy"] for r in results]
        print(f"mean window accuracy {np.mean(acc):.3f} (from {min(acc)} to {max(acc)})")
    if a.out:
        info = export(first, a.out, {"trained_on_mountings": a.train, "tested_on_mountings": a.test, "results": results}, tr)
        print(f"Saved {a.out}: {info['parameters']} parameters, largest difference from Keras "
              f"{info['largest_tflite_difference']:.1e}")


if __name__ == "__main__":
    main()
