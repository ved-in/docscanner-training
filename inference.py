import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import Rec, U2NetP, load


def load_weights(model, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    weights = weights.get("model", weights)
    if weights and all(key.startswith("model.") for key in weights):
        weights = {key[6:]: value for key, value in weights.items()}
    model.load_state_dict(weights)


def predict(image, seg, rec, device):
    small = cv2.resize(image, (288, 288))
    x = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None].to(device)

    with torch.no_grad():
        probability = seg(x)[0]
        mask = (probability > seg.cfg["tau"]).float()
        masked = mask * x
        flow = rec(masked)[-1]

    # The released inference code converts the predicted map to a sampling grid this way.
    grid = flow[0].cpu().numpy()
    grid = (2 * (grid / 286.8) - 1) * 0.99
    h, w = image.shape[:2]
    grid = np.stack([
        cv2.blur(cv2.resize(grid[0], (w, h)), (3, 3)),
        cv2.blur(cv2.resize(grid[1], (w, h)), (3, 3)),
    ], axis=-1)
    grid = torch.from_numpy(np.ascontiguousarray(grid)).float()[None]
    original = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
    rectified = F.grid_sample(original, grid, mode="bilinear", align_corners=True)

    mask = mask[0, 0].cpu().numpy()
    masked = masked[0].permute(1, 2, 0).cpu().numpy()
    rectified = rectified[0].permute(1, 2, 0).numpy()
    return mask, masked, rectified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seg", required=True, help="segmentation weights")
    parser.add_argument("--rec", required=True, help="rectification weights")
    parser.add_argument("--image", required=True, help="image to rectify")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg = U2NetP(load("seg.json")).to(device).eval()
    rec = Rec(load("rec.json")).to(device).eval()
    load_weights(seg, args.seg)
    load_weights(rec, args.rec)

    with Image.open(args.image) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
    _, _, rectified = predict(image, seg, rec, device)
    output = cv2.cvtColor((rectified * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    output_path = Path(__file__).resolve().parent / "rectified" / f"{Path(args.image).stem}_rec.png"
    output_path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(output_path), output)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
