"""
Rectify one image or a folder of document photos with the released Seg and Rec models.
An optional clockwise rotation is applied before inference.

For each image, resize RGB input to 288 x 288, predict and threshold the paper
mask, mask the image, then run Rec for the configured number of refinements.
The final backward map is converted with the released grid scaling
(2 * (flow / 286.8) - 1) * 0.99, resized to the original dimensions, blurred
with a 3 x 3 box filter, and used to sample the original photo. Architecture
settings come from seg.json and rec.json; outputs go under rectified/.
"""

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


def rotate_image(image, degrees):
    if degrees == 90:  return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180: return cv2.rotate(image, cv2.ROTATE_180)
    if degrees == 270: return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def predict(image, seg, rec, device):
    """Predict from an HWC RGB float image in [0, 1].

    Return the 288 x 288 mask and masked image plus a rectified image at the
    original input dimensions.
    """
    small = cv2.resize(image, (288, 288))
    x = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None].to(device)

    with torch.no_grad():
        probability = seg(x)[0]
        mask = (probability > seg.cfg["tau"]).float()
        masked = mask * x
        flow = rec(masked)[-1]

    # The released inference code uses these constants to convert the predicted
    # pixel-coordinate map to grid_sample coordinates.
    grid = flow[0].cpu().numpy()
    grid = (2 * (grid / 286.8) - 1) * 0.99
    h, w = image.shape[:2]
    # Resize the two grid channels separately, then blur each as in the released pipeline.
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
    parser.add_argument("--image", required=True, help="image file or folder of images to rectify")
    parser.add_argument(
        "--rotate", type=int, choices=(90, 180, 270),
        help="optionally rotate each input clockwise before inference",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if image_path.is_dir():
        images = sorted(
            path for path in image_path.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not images:
            parser.error(f"No PNG or JPEG images found in {image_path}")
    else:
        images = [image_path]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg = U2NetP(load("seg.json")).to(device).eval()
    rec = Rec(load("rec.json")).to(device).eval()
    load_weights(seg, args.seg)
    load_weights(rec, args.rec)

    output_dir = Path(__file__).resolve().parent / "rectified"
    output_dir.mkdir(exist_ok=True)
    for image_path in images:
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
        image = rotate_image(image, args.rotate)
        _, _, rectified = predict(image, seg, rec, device)
        output = cv2.cvtColor((rectified * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        output_path = output_dir / f"{image_path.stem}_rec.png"
        cv2.imwrite(str(output_path), output)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
