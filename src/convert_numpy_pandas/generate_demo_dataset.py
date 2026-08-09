"""
Generate a tiny synthetic demo dataset (simple images with/without a dark "pothole" blob).
Usage:
  python generate_demo_dataset.py --out data --n-per-class 30
Creates:
  data/train/pothole, data/train/no_pothole, data/test/pothole, data/test/no_pothole
"""
import argparse
import os
import random
from PIL import Image, ImageDraw
import math

def make_pothole_image(path, size=(128,128), with_pothole=True):
    img = Image.new("RGB", size, (200,200,200))
    draw = ImageDraw.Draw(img)
    # add background texture
    for i in range(200):
        x = random.randint(0, size[0]-1)
        y = random.randint(0, size[1]-1)
        shade = 180 + random.randint(-20,20)
        img.putpixel((x,y), (shade, shade, shade))
    if with_pothole:
        # draw a dark irregular blob
        cx = random.randint(size[0]//4, 3*size[0]//4)
        cy = random.randint(size[1]//4, 3*size[1]//4)
        r = random.randint(10, 28)
        for a in range(0, 360, 5):
            ra = r + random.randint(-int(r*0.5), int(r*0.5))
            x = int(cx + ra * math.cos(math.radians(a)))
            y = int(cy + ra * math.sin(math.radians(a)))
            draw.ellipse((x-3, y-3, x+3, y+3), fill=(30,30,30))
    return img

def generate(out_dir, n_per_class=30):
    for split in ("train", "test"):
        for cls, flag in (("pothole", True), ("no_pothole", False)):
            d = os.path.join(out_dir, split, cls)
            os.makedirs(d, exist_ok=True)
            n = n_per_class if split=="train" else max(3, n_per_class//10)
            for i in range(n):
                img = make_pothole_image(d, with_pothole=flag)
                img.save(os.path.join(d, f"{cls}_{i:03d}.png"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--n-per-class", type=int, default=30)
    args = parser.parse_args()
    generate(args.out, args.n_per_class)
    print("Demo dataset written to", args.out)
