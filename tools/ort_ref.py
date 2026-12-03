#!/usr/bin/env python3
"""Make a reference for `yolo_vk --selftest`: letterbox an image into the model input,
save it as input.bin (raw f32 NCHW), run ONNX Runtime and save its output as ref.bin.
Optional extra args: intermediate tensor names to also dump (as <name>.ref.bin) for debugging."""
import sys, numpy as np, onnx, onnxruntime as ort
from PIL import Image

model, image, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
m = onnx.load(model)
inp = m.graph.input[0]
_, _, H, W = [d.dim_value for d in inp.type.tensor_type.shape.dim]
img = Image.open(image).convert("RGB")
r = min(W / img.width, H / img.height)
nw, nh = round(img.width * r), round(img.height * r)
canvas = Image.new("RGB", (W, H), (114, 114, 114))
canvas.paste(img.resize((nw, nh), Image.BILINEAR), ((W - nw) // 2, (H - nh) // 2))
x = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
if extra:
    for name in extra:
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
names = [o.name for o in sess.get_outputs()]
outs = sess.run(names, {inp.name: x})
x.tofile(f"{outdir}/input.bin")
outs[0].astype(np.float32).tofile(f"{outdir}/ref.bin")
print("input", x.shape, "output", outs[0].shape)
for name, o in zip(names[1:], outs[1:]):
    o.astype(np.float32).tofile(f"{outdir}/{name.replace('/', '_')}.ref.bin")
    print("dumped", name, o.shape)
