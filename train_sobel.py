import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image, ImageDraw
import json

torch.manual_seed(42)
#sample learn or sm shi
def make_sample(size=64):
    img = Image.new("L", (size, size), 30)
    draw = ImageDraw.Draw(img)
    import random
    r = random.Random()
    shape = r.choice(["rect", "ellipse", "line"])
    x0, y0 = r.randint(5, size//2), r.randint(5, size//2)
    x1, y1 = r.randint(size//2, size-5), r.randint(size//2, size-5)
    fill = r.randint(180, 255)
    if shape == "rect":
        draw.rectangle([x0, y0, x1, y1], fill=fill)
    elif shape == "ellipse":
        draw.ellipse([x0, y0, x1, y1], fill=fill)
    else:
        draw.line([x0, y0, x1, y1], fill=fill, width=3)

    arr = np.array(img, dtype=np.float32) / 255.0

    def fixed_sobel(a):
        kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
        ky = kx.T
        from scipy.ndimage import convolve
        gx = convolve(a, kx)
        gy = convolve(a, ky)
        return np.abs(gx) + np.abs(gy)

    try:
        edge = fixed_sobel(arr)
    except ImportError:
        edge = np.abs(np.gradient(arr)[0]) + np.abs(np.gradient(arr)[1])

    edge = np.clip(edge, 0, 1)
    return torch.tensor(arr).unsqueeze(0).unsqueeze(0), \
           torch.tensor(edge).unsqueeze(0).unsqueeze(0)


class LearnedSobel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
        sx = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])
        sy = torch.tensor([[-1.,-2.,-1.],[0.,0.,0.],[1.,2.,1.]])
        with torch.no_grad():
            self.conv.weight[0, 0] = sx
            self.conv.weight[1, 0] = sy

    def forward(self, x):
        out = self.conv(x)
        gx, gy = out[:, 0:1], out[:, 1:2]
        return torch.abs(gx) + torch.abs(gy)


model = LearnedSobel()
opt = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
#training slop
print("Training...")
STEPS = 500
for step in range(STEPS):
    opt.zero_grad()
    imgs, gts = zip(*[make_sample() for _ in range(8)])
    imgs = torch.cat(imgs)
    gts = torch.cat(gts)
    pred = model(imgs)
    loss = loss_fn(pred, gts)
    loss.backward()
    opt.step()
    if (step+1) % 100 == 0:
        print(f"  step {step+1}/{STEPS}  loss={loss.item():.6f}")

print("Done.\n")

with torch.no_grad():
    w = model.conv.weight.numpy()

gx_float = w[0, 0]
gy_float = w[1, 0]

scale = 8.0 / max(np.abs(gx_float).max(), np.abs(gy_float).max())
gx_int = np.round(gx_float * scale).astype(int)
gy_int = np.round(gy_float * scale).astype(int)

print("Gx (float):\n", np.round(gx_float, 3))
print("Gy (float):\n", np.round(gy_float, 3))
print("Gx (int):\n", gx_int)
print("Gy (int):\n", gy_int)

payload = {
    "scale": float(scale),
    "gx_float": gx_float.tolist(),
    "gy_float": gy_float.tolist(),
    "gx_int": gx_int.tolist(),
    "gy_int": gy_int.tolist(),
}
with open("kernel_weights.json", "w") as f:
    json.dump(payload, f, indent=2)
print("\nSaved kernel_weights.json")

def fmt(arr):
    flat = arr.flatten().tolist()
    return "'{" + ", ".join(str(v) for v in flat) + "}"

vlog = f"""\
parameter signed [4:0] K_GX [0:8] = {fmt(gx_int)};
parameter signed [4:0] K_GY [0:8] = {fmt(gy_int)};
"""

with open("learned_kernel_params.vh", "w") as f:
    f.write(vlog)
print("Saved learned_kernel_params.vh\n")
print(vlog)
