"""Score demo/model.onnx on the whole PTB-XL test fold, then save 24 test ECGs for the demo page.

The 24 are drawn at random with a fixed seed: four with only each of the five labels, and four with more than one.
They are drawn before the model is run, so its mistakes are not filtered out.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "day-1-ptbxl-arrhythmia-classifier" / "src"))
from data import CLASSES, load_meta, load_signals, splits  # noqa: E402

df, y = load_meta()
raw = load_signals(df)
train, _, test = splits(df)
mean = raw[train].mean(axis=(0, 1), dtype=np.float64)
std = raw[train].std(axis=(0, 1), dtype=np.float64) + 1e-6
where = np.where(test)[0]

rng = np.random.default_rng(2026)
one = y[where].sum(1) == 1
picks = [w for c in range(5) for w in rng.choice(where[one & (y[where, c] == 1)], 4, replace=False)]
picks += list(rng.choice(where[~one], 4, replace=False))
rng.shuffle(picks)

net = ort.InferenceSession(str(HERE / "model.onnx"))
def predict(rows):
    x = ((raw[rows] - mean) / std).transpose(0, 2, 1).astype(np.float32)
    return 1 / (1 + np.exp(-net.run(None, {"ecg": x})[0]))

p = np.concatenate([predict(where[i:i + 128]) for i in range(0, len(where), 128)])
auc = [float(roc_auc_score(y[where, c], p[:, c])) for c in range(5)]
top = p.argmax(1)
summary = {
    "test_ecgs": int(len(where)), "macro_auroc": round(float(np.mean(auc)), 4), "auroc": dict(zip(CLASSES, np.round(auc, 4).tolist())),
    "top_answer_is_a_true_label": round(float(y[where][np.arange(len(where)), top].mean()), 4),
}
print(json.dumps(summary, indent=1))
assert abs(summary["macro_auroc"] - 0.921) < 0.002, "this model does not reproduce the published score"

micro = np.round(raw[picks] * 1000).clip(-32768, 32767).astype("<i2")
(HERE / "ecgs.bin").write_bytes(micro.transpose(0, 2, 1).tobytes())
shown = predict(picks)
(HERE / "ecgs.json").write_text(json.dumps({
    "classes": CLASSES, "mean": mean.round(6).tolist(), "std": std.round(6).tolist(), "summary": summary,
    "ecgs": [{"id": int(df.index[w]), "labels": [CLASSES[c] for c in np.where(y[w])[0]], "expected": q.round(3).tolist()} for w, q in zip(picks, shown)],
}, indent=1) + "\n")
