"""Load Doc3D samples for segmentation and rectification."""

import random
from pathlib import Path

import cv2
import h5py
import numpy as np
import OpenEXR
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset


def resize(x, size):
    # Keep the corner pixels aligned across the two sizes.
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=True)


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image.astype(np.float32) / 255.0


def load_bm(path):
    with h5py.File(path, "r") as f:
        return np.asarray(f["bm"]).transpose(2, 1, 0).astype(np.float32)


def load_exr(path):
    with OpenEXR.File(str(path)) as f:
        channels = f.channels()
        name = "RGB" if "RGB" in channels else "RGBA"
        return np.asarray(channels[name].pixels, dtype=np.float32)


def color_jitter(image):
    # The paper uses this to cover different lighting and document colors.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-20, 20)) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.2), 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.8, 1.2), 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class Doc3D(Dataset):
    """Return an image and mask, plus flow targets for rectification."""

    def __init__(
        self,
        root="data",
        mode="rec",
        split="train",
        size=288,
        augment=True,
        val=0.02,
        seed=0,
    ):
        if mode not in ("rec", "seg"):
            raise ValueError("mode must be 'rec' or 'seg'")
        if split not in ("train", "val", "all"):
            raise ValueError("split must be 'train', 'val', or 'all'")

        self.root = Path(root)
        self.mode = mode
        self.size = size
        self.augment = augment

        images = sorted((self.root / "img").glob("*/*.png"))
        if mode == "rec":
            images = [p for p in images if (self.root / "bm" / p.parent.name / f"{p.stem}.mat").is_file()]

        random.Random(seed).shuffle(images)
        n_val = max(1, int(len(images) * val))
        if split == "train":
            self.images = images[:-n_val]
        elif split == "val":
            self.images = images[-n_val:]
        else:
            self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        folder = path.parent.name
        wc_path = self.root / "wc" / folder / f"{path.stem}.exr"
        wc = load_exr(wc_path)

        mask = (wc[..., :3] != 0).any(axis=2).astype(np.float32)
        mask = resize(torch.from_numpy(mask)[None, None], self.size)
        mask = (mask > 0.5).float()[0]

        image = load_image(path)
        if self.mode == "rec" and self.augment:
            image = color_jitter(image)
        image = torch.from_numpy(image).permute(2, 0, 1)[None]
        image = resize(image, self.size)[0]

        if self.mode == "seg":
            return {"I": image, "M": mask}

        bm_path = self.root / "bm" / folder / f"{path.stem}.mat"
        bm = torch.from_numpy(load_bm(bm_path)).permute(2, 0, 1)[None]
        bm = resize(bm, self.size)[0]
        # Doc3D stores bm coordinates on MATLAB's 1-based pixel grid.
        bm = (bm - 1) * ((self.size - 1) / 447)

        uv_path = self.root / "uv" / folder / f"{path.stem}.exr"
        uv = load_exr(uv_path)
        valid = (wc[..., :3] != 0).any(axis=2)

        # g maps distorted-image pixels back to the flat page, opposite to bm.
        # Convert normalized UV to image pixels, flipping v to match image-row direction.
        # The renderer scales uv by 448 and indexes pixels from 1; convert to zero-based image coordinates.
        g = np.stack((uv[..., 0], 1 - uv[..., 1]), axis=0) * 448 - 1
        # UV is zero off the page, so fill before resizing to keep zeros from blending into page edges.
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        g = g[:, nearest[0], nearest[1]]
        g = torch.from_numpy(g)[None]
        g = resize(g, self.size)[0]
        # Convert g's stored coordinates to match the resized image grid.
        g = g * ((self.size - 1) / 447)

        return {"I": image * mask, "M": mask, "bm": bm, "g": g}
