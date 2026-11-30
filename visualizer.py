"""Local browser UI for inspecting Doc3D samples and running DocScanner modules."""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import random
import socket
import threading
import traceback
from io import BytesIO
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, Optional, Set, Tuple
from urllib.parse import parse_qs, urljoin, urlparse, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from dataset import load_bm, load_exr, load_image
from model import load
from model.rec import Rec
from model.seg import U2NetP

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "visualizer"
S = 288
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MODALITIES = ("img", "bm", "uv", "wc")
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_JSON_BYTES = 28 * 1024 * 1024


def resize_bilinear(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=True)


def resize_for_inference(image: np.ndarray, device: torch.device) -> torch.Tensor:
    small = cv2.resize(image, (S, S))
    return torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)[None].to(device)


def unwarp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    height, width = image.shape[-2:]
    flow = flow[0].detach().cpu().numpy()
    flow = (2 * (flow / 286.8) - 1) * 0.99
    x = cv2.blur(cv2.resize(flow[0], (width, height)), (3, 3))
    y = cv2.blur(cv2.resize(flow[1], (width, height)), (3, 3))
    grid = torch.from_numpy(np.ascontiguousarray(np.stack((x, y), axis=-1))).float()[None]
    return F.grid_sample(image.detach().cpu(), grid, mode="bilinear", align_corners=True)


def unwarp_gt(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    height, width = image.shape[-2:]
    grid = torch.stack([
        2 * flow[:, 0] / (width - 1) - 1,
        2 * flow[:, 1] / (height - 1) - 1,
    ], -1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class DatasetIndex:
    def __init__(
        self,
        root: str,
        seg_data: dict,
        rec_data: dict,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.samples: Dict[Tuple[str, str], Dict[str, Optional[Path]]] = {}
        self.sets: Dict[str, list] = {}
        images = self.root / "img"
        if not images.is_dir():
            raise FileNotFoundError(f"No img directory found at {images}")
        for set_dir in sorted(p for p in images.iterdir() if p.is_dir()):
            samples = []
            for image in sorted(p for p in set_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
                name = image.name
                stem = image.stem
                paths = {
                    "img": image,
                    "bm": self.root / "bm" / set_dir.name / (stem + ".mat"),
                    "uv": self.root / "uv" / set_dir.name / (stem + ".exr"),
                    "wc": self.root / "wc" / set_dir.name / (stem + ".exr"),
                }
                paths = {key: value if value.is_file() else None for key, value in paths.items()}
                item = {"set": set_dir.name, "name": name, "paths": paths}
                self.samples[(set_dir.name, name)] = paths
                samples.append(item)
            if samples:
                self.sets[set_dir.name] = samples
        if not self.sets:
            raise FileNotFoundError(f"No image samples found under {images}")
        self.data_cfg = {"seg": seg_data, "rec": rec_data}
        self.split_members = {
            "seg_train": self._split(seg_data, "seg", "train"),
            "seg_val": self._split(seg_data, "seg", "val"),
            "rec_train": self._split(rec_data, "rec", "train"),
            "rec_val": self._split(rec_data, "rec", "val"),
        }

    def _split(
        self,
        data: dict,
        mode: str,
        split: str,
    ) -> Set[Tuple[str, str]]:
        image_root = self.root / "img"
        sets = data.get("sets") or tuple(sorted(p.name for p in image_root.iterdir() if p.is_dir()))
        pairs: list[Tuple[str, str]] = []
        for set_name in sets:
            for image in sorted((image_root / set_name).glob("*.png")):
                if mode == "rec" and not (self.root / "bm" / set_name / (image.stem + ".mat")).is_file():
                    continue
                pairs.append((set_name, image.name))
        random.Random(data["seed"]).shuffle(pairs)
        n_val = max(1, int(len(pairs) * data["val"]))
        selected = pairs[:-n_val] if split == "train" else pairs[-n_val:]
        return set(selected)

    def split_name(
        self,
        set_name: str,
        name: str,
        mode: str,
    ) -> str:
        key = (set_name, name)
        if key in self.split_members[f"{mode}_train"]:
            return "train"
        if key in self.split_members[f"{mode}_val"]:
            return "validation"
        return "not in config"

    def get(
        self,
        set_name: str,
        name: str,
    ) -> Dict[str, Optional[Path]]:
        sample = self.samples.get((set_name, name))
        if sample is None:
            raise KeyError(f"Unknown sample {set_name}/{name}")
        return sample

    def summary(
        self,
    ) -> dict:
        sets = []
        for name, samples in self.sets.items():
            counts = {key: sum(s["paths"][key] is not None for s in samples) for key in MODALITIES}
            sets.append({"name": name, "count": len(samples), "modalities": counts})
        split_info = {}
        for mode, data in self.data_cfg.items():
            split_info[mode] = {
                "seed": data["seed"],
                "validation_fraction": data["val"],
                "training_count": len(self.split_members[f"{mode}_train"]),
                "validation_count": len(self.split_members[f"{mode}_val"]),
            }
        return {"root": str(self.root), "sets": sets, "total": len(self.samples), "splits": split_info}

    def list_samples(
        self,
        set_name: str,
        query: str = "",
        offset: int = 0,
        limit: int = 80,
        split: str = "all",
    ) -> dict:
        if set_name not in self.sets:
            raise KeyError(f"Unknown set {set_name}")
        if split != "all" and split not in self.split_members:
            raise ValueError(f"Unknown split {split}")
        q = query.casefold().strip()
        all_samples = self.sets[set_name]
        members = self.split_members.get(split)
        filtered = [
            s for s in all_samples
            if q in s["name"].casefold() and (members is None or (set_name, s["name"]) in members)
        ]
        page = filtered[offset : offset + limit]
        return {
            "set": set_name,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "samples": [
                {
                    "name": sample["name"],
                    "modalities": {key: sample["paths"][key] is not None for key in MODALITIES},
                    "splits": {
                        mode: self.split_name(set_name, sample["name"], mode)
                        for mode in ("seg", "rec")
                    },
                }
                for sample in page
            ],
        }


def png_bytes(
    rgb: np.ndarray,
) -> bytes:
    image = np.clip(rgb, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Could not encode preview image")
    return encoded.tobytes()


def decode_image_bytes(
    data: bytes,
) -> np.ndarray:
    if not data:
        raise ValueError("The image is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large (20 MB maximum)")
    try:
        with Image.open(BytesIO(data)) as source:
            rgb = np.asarray(source.convert("RGB"))
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Could not read this image. Use a PNG, JPEG, or another supported image format.") from exc
    height, width = rgb.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise ValueError("Image dimensions are too large (12 megapixels maximum)")
    return rgb.astype(np.float32) / 255.0


def jpeg_bytes(
    rgb: np.ndarray,
) -> bytes:
    image = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Could not encode preview image")
    return encoded.tobytes()


def validate_public_image_url(
    url: str,
) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Enter a public HTTP or HTTPS image URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Image URLs cannot contain login details")
    host = parsed.hostname
    try:
        addresses = {item[4][0].split("%", 1)[0] for item in socket.getaddrinfo(host, parsed.port, type=socket.SOCK_STREAM)}
    except (OSError, ValueError) as exc:
        raise ValueError("Could not find that image host") from exc
    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ValueError("Only public internet image URLs are allowed")
    return url.strip()


class PublicImageRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        next_url = urljoin(req.full_url, newurl)
        validate_public_image_url(next_url)
        return super().redirect_request(req, fp, code, msg, headers, next_url)


def fetch_public_image(
    url: str,
) -> np.ndarray:
    safe_url = validate_public_image_url(url)
    request = Request(safe_url, headers={"User-Agent": "DocScannerVisualizer/1.0", "Accept": "image/*"})
    opener = build_opener(PublicImageRedirectHandler())
    try:
        with opener.open(request, timeout=15) as response:
            validate_public_image_url(response.geturl())
            length = response.headers.get("Content-Length")
            if length and int(length) > MAX_IMAGE_BYTES:
                raise ValueError("Image is too large (20 MB maximum)")
            data = response.read(MAX_IMAGE_BYTES + 1)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not fetch that image: {exc}") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large (20 MB maximum)")
    return decode_image_bytes(data)


def coordinate_preview(
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    rgb = np.zeros((*x.shape, 3), dtype=np.uint8)
    rgb[..., 0] = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    rgb[..., 1] = (np.clip(y, 0, 1) * 255).astype(np.uint8)
    rgb[..., 2] = 28
    return rgb


def render_preview(
    paths: Dict[str, Optional[Path]],
    kind: str,
) -> bytes:
    path = paths.get("bm" if kind == "bm_rectified" else kind)
    if kind == "img":
        if path is None:
            raise FileNotFoundError("img is not available for this sample")
        return png_bytes(load_image(str(path)) * 255.0)
    if kind == "bm":
        if path is None:
            raise FileNotFoundError("bm is not available for this sample")
        bm = load_bm(str(path))
        h, w = bm.shape[:2]
        x = (bm[..., 0] - 1.0) / max(w - 1, 1)
        y = (bm[..., 1] - 1.0) / max(h - 1, 1)
        return png_bytes(coordinate_preview(x, y))
    if kind == "uv":
        if path is None:
            raise FileNotFoundError("uv is not available for this sample")
        uv = load_exr(str(path))
        return png_bytes(coordinate_preview(uv[..., 0], 1.0 - uv[..., 1]))
    if kind == "wc":
        if path is None:
            raise FileNotFoundError("wc is not available for this sample")
        wc = load_exr(str(path))[..., :3]
        valid = np.isfinite(wc).all(-1) & (wc != 0).any(-1)
        rgb = np.zeros((*wc.shape[:2], 3), dtype=np.uint8)
        if valid.any():
            values = wc[valid]
            lo = np.percentile(values, 2, axis=0)
            hi = np.percentile(values, 98, axis=0)
            denom = np.maximum(hi - lo, 1e-6)
            scaled = np.clip((wc - lo) / denom, 0.0, 1.0)
            rgb[valid] = (scaled[valid] * 255).astype(np.uint8)
        return png_bytes(rgb)
    if kind == "bm_rectified":
        if path is None:
            raise FileNotFoundError("bm is not available for this sample")
        image_path = paths.get("img")
        if image_path is None:
            raise FileNotFoundError("img is not available for this sample")
        image = load_image(str(image_path))
        tensor = torch.from_numpy(image).permute(2, 0, 1)[None]
        bm = torch.from_numpy(load_bm(str(path))).permute(2, 0, 1)[None] - 1.0
        rectified = unwarp_gt(tensor, bm)
        rgb = (rectified[0].clamp(0, 1) * 255.0).byte().permute(1, 2, 0).numpy()
        return png_bytes(rgb)
    raise KeyError(f"Unknown preview type {kind}")


class Inference:
    def __init__(
        self,
        seg_path: str,
        rec_path: str,
        cpu: bool = False,
    ) -> None:
        self.seg_path = Path(seg_path).expanduser().resolve()
        self.rec_path = Path(rec_path).expanduser().resolve()
        self.device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
        self.seg_cfg = load("seg.json")
        self.rec_cfg = load("rec.json")
        self.seg: Optional[U2NetP] = None
        self.rec: Optional[Rec] = None
        self.lock = threading.Lock()

    def status(
        self,
    ) -> dict:
        return {
            "device": str(self.device),
            "seg": {"path": str(self.seg_path), "available": self.seg_path.is_file(), "loaded": self.seg is not None},
            "rec": {"path": str(self.rec_path), "available": self.rec_path.is_file(), "loaded": self.rec is not None},
            "rec_iters": self.rec_cfg["iters"],
        }

    def _load_seg(
        self,
    ) -> U2NetP:
        if self.seg is None:
            if not self.seg_path.is_file():
                raise FileNotFoundError(f"Segmentation checkpoint not found: {self.seg_path}")
            net = U2NetP(self.seg_cfg)
            checkpoint = torch.load(self.seg_path, map_location="cpu", weights_only=True)
            weights = checkpoint.get("model", checkpoint)
            if weights and all(key.startswith("model.") for key in weights):
                weights = {key[6:]: value for key, value in weights.items()}
            net.load_state_dict(weights)
            self.seg = net.to(self.device).eval()
        return self.seg

    def _load_rec(
        self,
    ) -> Rec:
        if self.rec is None:
            if not self.rec_path.is_file():
                raise FileNotFoundError(f"Rectification checkpoint not found: {self.rec_path}")
            net = Rec(self.rec_cfg)
            checkpoint = torch.load(self.rec_path, map_location="cpu", weights_only=True)
            weights = checkpoint.get("model", checkpoint)
            if weights and all(key.startswith("model.") for key in weights):
                weights = {key[6:]: value for key, value in weights.items()}
            net.load_state_dict(weights)
            self.rec = net.to(self.device).eval()
        return self.rec

    def run(
        self,
        paths: Dict[str, Optional[Path]],
        do_seg: bool,
        do_rec: bool,
        iters: int,
    ) -> dict:
        image_path = paths.get("img")
        if image_path is None:
            raise FileNotFoundError("img is not available for this sample")
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        return self.run_image(image, paths, do_seg, do_rec, iters)

    def run_image(
        self,
        image: np.ndarray,
        paths: Optional[Dict[str, Optional[Path]]],
        do_seg: bool,
        do_rec: bool,
        iters: int,
    ) -> dict:
        if not do_seg and not do_rec:
            raise ValueError("Choose at least one module to run")
        original = torch.from_numpy(image).permute(2, 0, 1)[None].to(self.device)
        small = resize_for_inference(image, self.device)
        mask_source = "predicted" if do_seg else "wc"
        need_prediction = do_seg
        results = []

        with self.lock, torch.no_grad():
            probability = None
            predicted_mask = None
            if need_prediction:
                seg = self._load_seg()
                probability = seg(small)[0]
                predicted_mask = (probability > self.seg_cfg["tau"]).float()

            if do_seg:
                assert predicted_mask is not None
                mask_full = F.interpolate(predicted_mask, size=image.shape[:2], mode="nearest")[0, 0].cpu().numpy() > 0.5
                binary = np.repeat((mask_full.astype(np.uint8) * 255)[..., None], 3, axis=2)
                overlay = image.copy()
                tint = np.zeros_like(overlay)
                tint[..., 0], tint[..., 1], tint[..., 2] = 0.22, 1.0, 0.68
                overlay[mask_full] = overlay[mask_full] * 0.48 + tint[mask_full] * 0.52
                results.extend([
                    {"title": "Segmentation mask", "detail": "thresholded at tau", "image": base64.b64encode(png_bytes(binary)).decode("ascii")},
                    {"title": "Mask over source", "detail": "predicted paper region", "image": base64.b64encode(png_bytes(overlay * 255.0)).decode("ascii")},
                ])

            if do_rec:
                if mask_source == "wc":
                    wc_path = paths.get("wc") if paths is not None else None
                    if wc_path is None:
                        raise FileNotFoundError("wc ground-truth mask is not available for this sample")
                    wc = load_exr(str(wc_path))
                    valid = (wc[..., :3] != 0).any(-1).astype(np.float32)
                    wc_tensor = torch.from_numpy(valid)[None, None].to(self.device)
                    mask = (resize_bilinear(wc_tensor, S) > 0.5).float()
                else:
                    assert predicted_mask is not None
                    mask = predicted_mask
                rec = self._load_rec()
                flow = rec(mask * small, iters=iters)[-1]
                rectified = unwarp(original, flow)
                output = (rectified[0].clamp(0, 1) * 255.0).byte().permute(1, 2, 0).cpu().numpy()
                results.append({
                    "title": "Rectified image",
                    "detail": f"Rec · {iters} refinement steps · {mask_source} mask",
                    "image": base64.b64encode(png_bytes(output)).decode("ascii"),
                })
                bm_path = paths.get("bm") if paths is not None else None
                if paths is not None and bm_path is None:
                    results.append({
                        "title": "Ground-truth reconstruction",
                        "detail": "This sample has no BM map.",
                        "image": None,
                    })
                elif bm_path is not None:
                    results.append({
                        "title": "Ground-truth reconstruction",
                        "detail": "Doc3D image remapped with its BM map",
                        "image": base64.b64encode(render_preview(paths, "bm_rectified")).decode("ascii"),
                    })
        return {"results": results, "device": str(self.device)}


class App:
    def __init__(
        self,
        index: DatasetIndex,
        inference: Inference,
    ) -> None:
        self.index = index
        self.inference = inference

    def handler(
        self,
    ):
        app = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "DocScannerVisualizer/1.0"

            def _send(
                self,
                body: bytes,
                content_type: str,
                status: int = 200,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(
                self,
                data: dict,
                status: int = 200,
            ) -> None:
                self._send(json.dumps(data).encode("utf-8"), "application/json; charset=utf-8", status)

            def _query(
                self,
            ) -> dict:
                return parse_qs(urlparse(self.path).query)

            def do_GET(self) -> None:
                route = urlparse(self.path).path
                try:
                    if route == "/health":
                        self._json({"ok": True})
                        return
                    if route == "/" or route == "/index.html":
                        self._send((WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
                        return
                    if route in ("/styles.css", "/app.js"):
                        mime = "text/css; charset=utf-8" if route.endswith(".css") else "text/javascript; charset=utf-8"
                        self._send((WEB / route.lstrip("/")).read_bytes(), mime)
                        return
                    if route.startswith("/fonts/"):
                        font_name = Path(route).name
                        font_path = WEB / "fonts" / font_name
                        if font_path.suffix == ".woff2" and font_path.is_file():
                            self._send(font_path.read_bytes(), "font/woff2")
                            return
                        self._json({"error": "Not found"}, 404)
                        return
                    if route == "/api/sets":
                        self._json(app.index.summary())
                        return
                    if route == "/api/status":
                        self._json(app.inference.status())
                        return
                    if route == "/api/samples":
                        query = self._query()
                        set_name = query.get("set", [""])[0]
                        text = query.get("q", [""])[0]
                        offset = max(0, int(query.get("offset", ["0"])[0]))
                        limit = min(200, max(1, int(query.get("limit", ["80"])[0])))
                        split = query.get("split", ["all"])[0]
                        self._json(app.index.list_samples(set_name, text, offset, limit, split))
                        return
                    if route == "/api/preview":
                        query = self._query()
                        sample = app.index.get(query.get("set", [""])[0], query.get("name", [""])[0])
                        kind = query.get("kind", [""])[0]
                        self._send(render_preview(sample, kind), "image/png")
                        return
                    self._json({"error": "Not found"}, 404)
                except (KeyError, ValueError, FileNotFoundError) as exc:
                    self._json({"error": str(exc)}, 404 if isinstance(exc, (KeyError, FileNotFoundError)) else 400)
                except Exception as exc:
                    traceback.print_exc()
                    self._json({"error": str(exc)}, 500)

            def do_POST(self) -> None:
                route = urlparse(self.path).path
                try:
                    if route == "/api/import-url":
                        length = int(self.headers.get("Content-Length", "0"))
                        if length > 16_384:
                            raise ValueError("Request is too large")
                        body = json.loads(self.rfile.read(length) or b"{}")
                        image = fetch_public_image(str(body.get("url", "")))
                        self._send(jpeg_bytes(image), "image/jpeg")
                        return
                    if route == "/api/run-image":
                        length = int(self.headers.get("Content-Length", "0"))
                        if length > MAX_IMAGE_BYTES:
                            raise ValueError("Image is too large (20 MB maximum)")
                        image = decode_image_bytes(self.rfile.read(length))
                        query = parse_qs(urlparse(self.path).query)
                        do_seg = query.get("seg", ["false"])[0].lower() == "true"
                        do_rec = query.get("rec", ["false"])[0].lower() == "true"
                        iters = int(query.get("iters", [str(app.inference.rec_cfg["iters"])])[0])
                        if not 1 <= iters <= app.inference.rec_cfg["iters"]:
                            raise ValueError(f"iters must be from 1 to {app.inference.rec_cfg['iters']}")
                        self._json(app.inference.run_image(image, None, do_seg, do_rec, iters))
                        return
                    if route != "/api/run":
                        self._json({"error": "Not found"}, 404)
                        return
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > MAX_JSON_BYTES:
                        raise ValueError("Request is too large")
                    body = json.loads(self.rfile.read(length) or b"{}")
                    set_name = str(body.get("set", ""))
                    name = str(body.get("name", ""))
                    paths = app.index.get(set_name, name)
                    do_seg = bool(body.get("seg", False))
                    do_rec = bool(body.get("rec", False))
                    iters = int(body.get("iters", app.inference.rec_cfg["iters"]))
                    if not 1 <= iters <= app.inference.rec_cfg["iters"]:
                        raise ValueError(f"iters must be from 1 to {app.inference.rec_cfg['iters']}")
                    self._json(app.inference.run(paths, do_seg, do_rec, iters))
                except (KeyError, ValueError, FileNotFoundError) as exc:
                    self._json({"error": str(exc)}, 404 if isinstance(exc, (KeyError, FileNotFoundError)) else 400)
                except Exception as exc:
                    traceback.print_exc()
                    self._json({"error": str(exc)}, 500)

            def log_message(self, format: str, *args: object) -> None:
                print(f"[{self.log_date_time_string()}] {format % args}")

        return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse Doc3D samples and run DocScanner locally")
    parser.add_argument("--root", default=str(ROOT / "data"), help="Doc3D root containing img/, bm/, uv/, wc/ (default: data/)")
    parser.add_argument("--seg", default=str(ROOT / "runs" / "seg" / "best.pth"), help="segmentation checkpoint")
    parser.add_argument("--rec", default=str(ROOT / "runs" / "rec" / "best.pth"), help="rectification checkpoint")
    parser.add_argument("--host", default="127.0.0.1", help="local interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cpu", action="store_true", help="run inference on CPU")
    args = parser.parse_args()

    with (ROOT / "seg.json").open() as f:
        seg_data = json.load(f)["data"]
    with (ROOT / "rec.json").open() as f:
        rec_data = json.load(f)["data"]
    index = DatasetIndex(args.root, seg_data, rec_data)
    inference = Inference(args.seg, args.rec, args.cpu)
    app = App(index, inference)
    server = HTTPServer((args.host, args.port), app.handler())
    print(f"DocScanner Visualizer: http://{args.host}:{args.port}")
    print(f"Data root: {index.root} · {len(index.samples):,} images across {len(index.sets)} sets")
    print(f"Inference device: {inference.device} · checkpoints load the first time a module runs")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nVisualizer stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
