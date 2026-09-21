"""
train_and_quantize.py
----------------------
Stage 1 of the Basys3 MNIST accelerator project.

Trains a tiny MLP (784 -> HIDDEN -> 10) on MNIST, then quantizes
weights/biases to 8-bit signed integers and exports everything as
.mem hex files that Verilog's $readmemh can load directly into
block RAM.

Requirements:
    pip install torch torchvision numpy

Usage:
    python train_and_quantize.py

Outputs (all in ./fpga_export/):
    w1.mem       - int8  weights, layer 1 (784 x HIDDEN), row-major
    b1.mem       - int32 biases,  layer 1 (HIDDEN), pre-scaled to match
                   layer 1's accumulator (see quantize_bias_to_scale)
    w2.mem       - int8  weights, layer 2 (HIDDEN x 10), row-major
    b2.mem       - int32 biases,  layer 2 (10), pre-scaled to match
                   layer 2's accumulator
    scales.txt   - weight scale factors + the fixed-point math notes
    test_images/ - a handful of sample MNIST images as 8-bit .mem
                   files (784 bytes each, values 0-255), plus their
                   true labels in test_labels.txt, for UART testing
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
HIDDEN = 16          # hidden layer size -- keep small for block RAM budget
EPOCHS = 8
BATCH_SIZE = 128
LR = 1e-3
OUT_DIR = "fpga_export"
NUM_TEST_SAMPLES = 10   # how many sample images to export for UART testing

# Training uses ToTensor()'s standard 0-1 pixel range, but hardware feeds
# raw 0-255 bytes over UART. INPUT_SCALE is the conversion: pixel_real =
# pixel_raw * INPUT_SCALE. This gets folded into the bias quantization math
# below so the training-time input range and the hardware-time input range
# don't need to match -- only the bookkeeping needs to be correct.
INPUT_SCALE = 1.0 / 255.0

# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------
class TinyMLP(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def train():
    # Standard 0-1 normalization -- this is what the model actually trains
    # well with. We do NOT try to match the hardware's raw 0-255 byte feed
    # here; that mismatch is instead accounted for exactly in the bias
    # quantization math in export() via INPUT_SCALE. Hardware stays simple;
    # all the scale bookkeeping happens in Python at export time.
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)

        # quick eval
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        acc = 100.0 * correct / total
        print(f"Epoch {epoch+1}/{EPOCHS}  loss={total_loss/len(train_ds):.4f}  test_acc={acc:.2f}%")

    return model, test_ds


# ---------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------
def quantize_weight(t: torch.Tensor):
    """
    Symmetric int8 quantization: scale = max(abs(t)) / 127
    Returns (int8_array, scale)
    """
    t = t.detach().cpu().numpy()
    max_val = np.abs(t).max()
    scale = max_val / 127.0 if max_val > 0 else 1.0
    q = np.round(t / scale).astype(np.int8)
    return q, scale


def quantize_bias_to_scale(t: torch.Tensor, target_scale: float, bits: int = 16):
    """
    Quantize a bias tensor so it shares the SAME scale as the accumulator
    it will be added to in hardware:

        bias_int = round(bias_real / target_scale)

    target_scale must match the accumulator's implicit scale at the point
    the bias is added -- see the call sites in export() for the exact
    formula per layer (includes INPUT_SCALE for layer 1, and the combined
    weight-scale product for layer 2).

    Stored as a signed integer with 'bits' bits (we use int32 here, since
    small scale products can make the resulting bias integer quite large).
    """
    t = t.detach().cpu().numpy()
    q = np.round(t / target_scale)
    limit = 2 ** (bits - 1) - 1
    max_abs = np.abs(q).max()
    if max_abs > limit:
        print(f"WARNING: bias value {max_abs} exceeds int{bits} range "
              f"(+/-{limit}). Widen 'bits' or check weight_scale.")
    q = np.clip(q, -limit - 1, limit).astype(np.int32)  # int32 container, values fit in 'bits'
    return q


def write_mem_file(path, values, bits=8):
    """Write values as two's-complement hex, one per line, width = bits/4 hex digits."""
    hex_digits = bits // 4
    mask = (1 << bits) - 1
    with open(path, "w") as f:
        for v in values.flatten():
            f.write(format(int(v) & mask, f"0{hex_digits}x") + "\n")


def export(model: TinyMLP, test_ds):
    os.makedirs(OUT_DIR, exist_ok=True)
    img_dir = os.path.join(OUT_DIR, "test_images")
    os.makedirs(img_dir, exist_ok=True)

    w1, s1 = quantize_weight(model.fc1.weight)   # shape (HIDDEN, 784)
    w2, s2 = quantize_weight(model.fc2.weight)   # shape (10, HIDDEN)

    # Biases quantized to match the accumulator scale they're added into.
    #   layer1 accumulator scale = weight_scale1 * INPUT_SCALE
    #     (raw pixel bytes 0-255 fed directly; INPUT_SCALE converts to the
    #      0-1 range the weights were actually trained against)
    #   layer2 accumulator scale = weight_scale2 * (layer1 accumulator scale)
    #     (hidden activations pass to layer 2 as raw integers, unrescaled)
    # These products can be tiny, making the resulting bias integers large,
    # so store as int32 (see WARNING check inside quantize_bias_to_scale).
    b1 = quantize_bias_to_scale(model.fc1.bias, target_scale=s1 * INPUT_SCALE, bits=32)
    b2 = quantize_bias_to_scale(model.fc2.bias, target_scale=s1 * s2 * INPUT_SCALE, bits=32)

    # Store weights row-major, one neuron's full input-weight row per
    # line group -- easiest to index in Verilog as weight_mem[neuron*784 + input]
    write_mem_file(os.path.join(OUT_DIR, "w1.mem"), w1, bits=8)
    write_mem_file(os.path.join(OUT_DIR, "b1.mem"), b1, bits=32)
    write_mem_file(os.path.join(OUT_DIR, "w2.mem"), w2, bits=8)
    write_mem_file(os.path.join(OUT_DIR, "b2.mem"), b2, bits=32)

    with open(os.path.join(OUT_DIR, "scales.txt"), "w") as f:
        f.write(f"layer1_weight_scale = {s1}\n")
        f.write(f"layer2_weight_scale = {s2}\n")
        f.write(f"input_scale (raw pixel -> training range) = {INPUT_SCALE}\n")
        f.write("\nBiases are already pre-scaled to match their accumulator's\n")
        f.write("integer domain, so hardware just adds them directly:\n")
        f.write("    hidden_preact_int = acc1 + b1_int          (b1.mem, int32)\n")
        f.write("    output_preact_int = acc2 + b2_int          (b2.mem, int32)\n")
        f.write("No rescaling needed between layers -- hidden layer activations\n")
        f.write("are passed to layer 2 as raw integers (post-ReLU, post-bias).\n")
        f.write("\nTo recover a REAL value at the very end (not needed for argmax,\n")
        f.write("since argmax is invariant to positive scaling):\n")
        f.write("    real_output = output_preact_int * layer1_weight_scale * layer2_weight_scale * input_scale\n")

    # Export a handful of sample test images for UART testing
    labels = []
    for i in range(NUM_TEST_SAMPLES):
        img, label = test_ds[i]
        # img is in 0-1 range (standard ToTensor); convert to raw 0-255
        # bytes to match what the hardware will receive over UART.
        img_np = (img.numpy().reshape(-1) * 255).clip(0, 255).astype(np.uint8)  # 784 values, 0-255
        mem_path = os.path.join(img_dir, f"test_{i}_label{label}.mem")
        with open(mem_path, "w") as f:
            for px in img_np:
                f.write(format(int(px), "02x") + "\n")
        labels.append((i, label))

    with open(os.path.join(img_dir, "test_labels.txt"), "w") as f:
        for i, label in labels:
            f.write(f"test_{i}: label={label}\n")

    print(f"\nExported quantized model + {NUM_TEST_SAMPLES} test images to ./{OUT_DIR}/")
    print(f"w1.mem: {w1.shape[0]*w1.shape[1]} bytes | w2.mem: {w2.shape[0]*w2.shape[1]} bytes")


if __name__ == "__main__":
    model, test_ds = train()
    export(model, test_ds)