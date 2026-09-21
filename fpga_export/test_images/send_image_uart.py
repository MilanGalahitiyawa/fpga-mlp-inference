"""
send_image_uart.py
-------------------
Sends a 28x28 grayscale image (784 bytes) to the Basys3 over UART at
9600 baud, matching uart_rx.v's protocol (8N1, MSB-first byte order
doesn't matter here -- it's just raw bytes).

Two input modes:
  1. A real image file (photo, drawing, screenshot) -- gets resized to
     28x28, converted to grayscale, and optionally inverted to match
     MNIST's "white digit on black background" convention.
  2. One of the .mem hex files exported by train_and_quantize.py (e.g.
     fpga_export/test_images/test_0_label7.mem) -- sent as-is, useful
     for confirming the hardware matches what simulation already passed.

Requirements:
    pip install pyserial pillow numpy

Usage:
    # Send a real photo/drawing of a digit:
    python send_image_uart.py --port COM5 --image my_digit.png --invert

    # Re-send a known-good test image (sanity check against simulation):
    python send_image_uart.py --port COM5 --mem fpga_export/test_images/test_0_label7.mem

    # List available serial ports if you're not sure which COM port to use:
    python send_image_uart.py --list-ports
"""

import argparse
import sys
import time

import numpy as np
import serial
import serial.tools.list_ports
from PIL import Image

BAUD_RATE = 9600
IMAGE_BYTES = 784  # 28 x 28


def list_ports():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("No serial ports found.")
        return
    print("Available serial ports:")
    for p in ports:
        print(f"  {p.device}  -  {p.description}")


def load_from_image(path: str, invert: bool) -> bytes:
    """
    Load a real image file, convert to 28x28 grayscale raw bytes (0-255).
    'invert' should be True if your source image is dark digit on light
    background (e.g. pen on paper) -- MNIST expects the opposite: a
    bright digit on a dark background.
    """
    img = Image.open(path).convert("L")          # grayscale
    img = img.resize((28, 28), Image.LANCZOS)    # match MNIST dimensions
    arr = np.array(img, dtype=np.uint8)

    if invert:
        arr = 255 - arr

    return arr.tobytes()  # 784 raw bytes, row-major (matches training layout)


def load_from_mem(path: str) -> bytes:
    """
    Load one of train_and_quantize.py's exported .mem files (one 2-digit
    hex byte per line) and convert back to raw bytes.
    """
    values = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            values.append(int(line, 16))

    if len(values) != IMAGE_BYTES:
        print(f"WARNING: expected {IMAGE_BYTES} bytes, got {len(values)} "
              f"from {path}. Sending anyway, but this looks wrong.")

    return bytes(values)


def send_image(port: str, baud: int, image_bytes: bytes):
    if len(image_bytes) != IMAGE_BYTES:
        print(f"ERROR: image is {len(image_bytes)} bytes, expected exactly "
              f"{IMAGE_BYTES}. Aborting -- sending a partial/oversized "
              f"image will desync image_mem on the FPGA.")
        sys.exit(1)

    print(f"Opening {port} at {baud} baud...")
    with serial.Serial(port, baud, timeout=2) as ser:
        # Small delay: some boards reset their USB-UART bridge on connect,
        # so give it a moment before sending real data.
        time.sleep(0.5)

        print(f"Sending {len(image_bytes)} bytes...")
        start_time = time.time()
        ser.write(image_bytes)
        ser.flush()
        elapsed = time.time() - start_time

        print(f"Done in {elapsed:.3f}s.")
        print("Check the Basys3's 7-segment display for the predicted digit.")
        print("(Nothing is sent back over UART in this design -- the result")
        print(" is display-only.)")


def main():
    parser = argparse.ArgumentParser(description="Send an image to the Basys3 MLP accelerator over UART.")
    parser.add_argument("--port", help="Serial port, e.g. COM5 (Windows) or /dev/ttyUSB0 (Linux)")
    parser.add_argument("--baud", type=int, default=BAUD_RATE, help=f"Baud rate (default {BAUD_RATE}, must match uart_rx.v)")
    parser.add_argument("--image", help="Path to a real image file (png/jpg/etc.)")
    parser.add_argument("--invert", action="store_true", help="Invert grayscale (use if your image is dark digit on light background)")
    parser.add_argument("--mem", help="Path to a .mem hex file exported by train_and_quantize.py")
    parser.add_argument("--list-ports", action="store_true", help="List available serial ports and exit")

    args = parser.parse_args()

    if args.list_ports:
        list_ports()
        return

    if not args.port:
        print("ERROR: --port is required (use --list-ports to see options).")
        sys.exit(1)

    if args.image and args.mem:
        print("ERROR: pass either --image or --mem, not both.")
        sys.exit(1)

    if args.image:
        image_bytes = load_from_image(args.image, args.invert)
    elif args.mem:
        image_bytes = load_from_mem(args.mem)
    else:
        print("ERROR: must pass either --image <file> or --mem <file>.")
        sys.exit(1)

    send_image(args.port, args.baud, image_bytes)


if __name__ == "__main__":
    main()
