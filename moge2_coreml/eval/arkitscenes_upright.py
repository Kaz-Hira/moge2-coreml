"""Preserve wide/lowres_depth/highres_depth alignment for depth upsampling."""
from dataclasses import dataclass
import json
import csv

ROTATIONS = {'Up': 0, 'Left': 3, 'Right': 1, 'Down': 2}


def rotate_pixels(u, v, shape, turns):
    """Counter-clockwise pixel coordinate transform matching np.rot90."""
    h, w = shape
    for _ in range(turns % 4):
        u, v = v, w - 1 - u
        h, w = w, h
    return u, v


def rotate_camera(K, shape, turns):
    """Intrinsics with positive focal lengths after in-plane image rotation."""
    camera = np.asarray(K).copy()
    h, w = shape
    for _ in range(turns % 4):
        fx, fy, cx, cy = camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2]
        camera = np.array([[fy, 0, cy], [0, fx, w - 1 - cx], [0, 0, 1]], dtype=camera.dtype)
        h, w = w, h
    return camera
from pathlib import Path
import numpy as np
from PIL import Image


def resize_depth(depth, shape):
    h, w = shape
    return np.asarray(Image.fromarray(np.asarray(depth, dtype=np.float32)).resize((w,h), Image.Resampling.NEAREST))


def valid_mask(gt):
    return np.isfinite(gt) & (gt >= 0.5) & (gt <= 4.0)


@dataclass
class Frame:
    video_id: str
    name: str
    rgb: np.ndarray
    arkit: np.ndarray
    faro: np.ndarray
    K: np.ndarray
    mask: np.ndarray
    sky_direction: str = 'Up'
    turns: int = 0
    original_shape: tuple | None = None


class ARKitScenes:
    def __init__(self, root='data/arkitscenes', frames_per_video=25, upright=False):
        self.root = Path(root)
        self.upright = upright
        metadata = self.root/'upsampling/metadata.csv'
        self.directions = {}
        if metadata.exists():
            with metadata.open() as stream:
                self.directions = {row['video_id']: row['sky_direction'] for row in csv.DictReader(stream)}
        if upright and not metadata.exists():
            raise ValueError('upright requires metadata.csv')
        self.video_ids = json.loads((self.root/'selection.json').read_text())['video_ids']
        self.samples = []
        for vid in self.video_ids:
            folder = self.root/'upsampling/Validation'/vid
            common = {p.name for p in (folder/'wide').glob('*.png')}
            for asset in ('lowres_depth','highres_depth'):
                common &= {p.name for p in (folder/asset).glob('*.png')}
            # Metrics are undefined for frames with no ground-truth pixels in 0.5–4 m.
            common = [n for n in common if valid_mask(np.asarray(Image.open(folder/'highres_depth'/n),dtype=np.float32)/1000).any()]
            names = sorted(common, key=lambda n: float(Path(n).stem.split('_')[-1]))
            if len(names) < frames_per_video:
                raise ValueError(f'{vid}: {len(names)} < {frames_per_video}')
            indices = np.linspace(0,len(names)-1,frames_per_video).round().astype(int)
            self.samples.extend((vid,names[i]) for i in indices)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        vid, name = self.samples[index]
        folder = self.root/'upsampling/Validation'/vid
        rgb = np.asarray(Image.open(folder/'wide'/name).convert('RGB'))
        faro = np.asarray(Image.open(folder/'highres_depth'/name), dtype=np.float32)/1000
        arkit = np.asarray(Image.open(folder/'lowres_depth'/name), dtype=np.float32)/1000
        faro = resize_depth(faro, rgb.shape[:2])
        arkit = resize_depth(arkit, rgb.shape[:2])
        timestamp = float(Path(name).stem.split('_')[-1])
        cameras = list((self.root/'raw/Validation'/vid/'lowres_wide_intrinsics').glob('*.pincam'))
        if not cameras:
            raise ValueError(f'missing intrinsics for {vid}')
        camera = min(cameras,key=lambda p: abs(float(p.stem.split('_')[-1])-timestamp))
        if abs(float(camera.stem.split('_')[-1])-timestamp) > 0.1:
            raise ValueError(f'intrinsics timestamp mismatch: {name}, {camera.name}')
        w,h,fx,fy,cx,cy = np.loadtxt(camera).ravel()
        sx,sy = rgb.shape[1]/w,rgb.shape[0]/h
        K = np.array([[fx*sx,0,cx*sx],[0,fy*sy,cy*sy],[0,0,1]],dtype=np.float32)
        direction = self.directions.get(vid, 'Up')
        turns = ROTATIONS[direction] if self.upright else 0
        original_shape = faro.shape
        K = rotate_camera(K, original_shape, turns)
        rgb, arkit, faro = (np.rot90(a, turns).copy() for a in (rgb, arkit, faro))
        return Frame(vid,name,rgb,arkit,faro,K,valid_mask(faro),direction,turns,original_shape)
