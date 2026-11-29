"""
Doc3D loader for the segmentation and rectification stages.

Layout:
    data/img/<set>/<name>.png  448 x 448 distorted images
    data/bm/<set>/<name>.mat   448 x 448 x 2 backward maps (Rec only; MATLAB v7.3 / HDF5)
    data/uv/<set>/<name>.exr   448 x 448 forward maps (Rec only)
    data/wc/<set>/<name>.exr   448 x 448 paper coordinates (both modes)

bm[r, c] = (x, y) is the 1-based point in the distorted image sampled by rectified pixel (r, c).
uv stores normalized (u, v), with v measured from the bottom of the image. The loader converts both
maps to the resized image's pixel frame. The image gives I, bm gives the Rec target, wc supplies M,
and uv supplies g; the mask and forward map are not derived from bm.
"""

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
    """Resize a BCHW tensor with bilinear interpolation on aligned corner pixels."""
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=True)


def load_image(path):
    """Read an image as RGB float32 in the [0, 1] range."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image.astype(np.float32) / 255.0


def load_bm(path):
    # MATLAB v7.3 stores the HDF5 array with reversed dimensions as [2, W, H].
    # Put the coordinate channels last so the image and map grids line up.
    with h5py.File(path, "r") as f:
        return np.asarray(f["bm"]).transpose(2, 1, 0).astype(np.float32)


def load_exr(path):
    # uv and wc are 32-bit float EXRs with RGB or RGBA channels. Read them with
    # OpenEXR instead of relying on this machine's OpenCV build supporting EXR.
    with OpenEXR.File(str(path)) as f:
        channels = f.channels()
        name = "RGB" if "RGB" in channels else "RGBA"
        return np.asarray(channels[name].pixels, dtype=np.float32)


def color_jitter(image):
    # The paper mentions HSV jitter for Rec but gives no magnitudes, and the released
    # repo has no trainer. Our local choice is hue +/-20 degrees and S/V scaled by 0.8-1.2.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    # With float32 RGB input, OpenCV represents H in [0, 360) and S/V in [0, 1].
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-20, 20)) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.2), 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * random.uniform(0.8, 1.2), 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


class Doc3D(Dataset):
    """Return batches for the two stages.

    Seg returns I and M. Rec returns the masked image, M, bm in resized-image
    coordinates, and g, the forward map from the distorted image to the flat page.
    The 2% validation split and its seed are local choices.
    """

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

        # M is the renderer's paper coverage in wc: a pixel is paper if any RGB
        # coordinate is nonzero. Resize it, then threshold at 0.5 to get a binary mask.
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
        # bm is 1-based. Resize the map's spatial grid, subtract one from its coordinate
        # values, then scale those values from the 448-pixel frame to the size-pixel frame.
        bm = (bm - 1) * ((self.size - 1) / 447)

        uv_path = self.root / "uv" / folder / f"{path.stem}.exr"
        uv = load_exr(uv_path)
        valid = (wc[..., :3] != 0).any(axis=2)

        # Eq. (12): g maps distorted-image coordinates to the flat page; bm maps rectified
        # pixels back into the distorted image. Sampling g at bm should recover rectified
        # coordinates. Doc3D stores uv in [0, 1], with v measured from the bottom and zero off-paper.
        # Its uv2mp.m renderer uses (u, 1-v) * 448 and MATLAB's 1-based pixels, giving
        # zero-based coordinates (u, 1-v) * 448 - 1. bm uses 1-based coordinates too.
        g = np.stack((uv[..., 0], 1 - uv[..., 1]), axis=0) * 448 - 1
        # UV is zero off-paper, but line_loss samples g at every bm location, including
        # pixels just outside M. Fill from the nearest paper coordinate at 448 x 448 first;
        # otherwise resizing blends zero values into the page edge and changes the line loss.
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        g = g[:, nearest[0], nearest[1]]
        g = torch.from_numpy(g)[None]
        g = resize(g, self.size)[0]
        # Convert g's coordinate values from the 448-pixel frame to the resized image grid.
        g = g * ((self.size - 1) / 447)

        return {"I": image * mask, "M": mask, "bm": bm, "g": g}
