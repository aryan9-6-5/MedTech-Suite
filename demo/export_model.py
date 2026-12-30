"""Turn results/best.pt into demo/model.onnx for the browser. Weights are stored in half precision (9 MB instead of 18)."""
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "day-1-ptbxl-arrhythmia-classifier" / "src"))
from model import ECGResNet  # noqa: E402

model = ECGResNet()
model.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True))
model.eval()
out = HERE / "model.onnx"
x = torch.randn(1, 12, 1000)
torch.onnx.export(model, x, out, input_names=["ecg"], output_names=["logits"], dynamic_axes={"ecg": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)

g = onnx.load(out)
casts = []
for i, t in enumerate(g.graph.initializer):
    if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 64:
        name, half = t.name, numpy_helper.to_array(t).astype(np.float16)
        g.graph.initializer[i].CopyFrom(numpy_helper.from_array(half, name + "_half"))
        casts.append(helper.make_node("Cast", [name + "_half"], [name], to=TensorProto.FLOAT))
for c in reversed(casts):
    g.graph.node.insert(0, c)
onnx.checker.check_model(g)
onnx.save(g, out)

import onnxruntime as ort  # noqa: E402

with torch.no_grad():
    gap = np.abs(ort.InferenceSession(str(out)).run(None, {"ecg": x.numpy()})[0] - model(x).numpy()).max()
print(f"{out.stat().st_size / 1e6:.1f} MB, largest difference from PyTorch {gap:.5f}")
