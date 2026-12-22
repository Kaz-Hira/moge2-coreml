"""Load the NumPy reference read-only and generate small fixtures for Swift."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--reference',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'moge2_coreml/moge_post.py',
    )
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    # Reference tree is read-only; avoid generating __pycache__.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('moge_post_reference', args.reference)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    cases = []

    def add(name, p, mask, scale, fov):
        h, w = p.shape[:2]
        focal = (w/h) / np.sqrt(1+(w/h)**2) / np.tan(np.deg2rad(np.float32(fov)/2))
        d = ref.depth_from_outputs(p, scale, mask, fov, apply_mask=True)
        cases.append(dict(name=name, width=w, height=h, points=p.reshape(-1).tolist(),
                          mask=mask.reshape(-1).tolist(), metricScale=float(scale), fovX=fov,
                          shift=float(ref.recover_shift(p, mask > .5, focal)),
                          depth=[float(x) if np.isfinite(x) else None for x in d.reshape(-1)]))

    for n, (h, w, shift) in enumerate([(31, 47, .3), (49, 33, -.2), (17, 23, .6)]):
        a = w/h
        sx, sy = a/np.sqrt(1+a*a), 1/np.sqrt(1+a*a)
        u, v = np.meshgrid(np.linspace(-sx*(w-1)/w, sx*(w-1)/w, w),
                           np.linspace(-sy*(h-1)/h, sy*(h-1)/h, h))
        z = 2 + .2*u + .1*v
        p = np.stack([u*z/1.1, v*z/1.1, z-shift], -1).astype(np.float32)
        p += np.random.default_rng(n).normal(0, .003, p.shape).astype(np.float32)
        mask = np.ones((h,w), np.float32)
        mask[::5, ::3] = .5
        if n == 2:
            mask[:] = 0
        add('synthetic_'+str(n), p, mask, 1.7, 65.)
    if args.model:
        import coremltools as ct
        model = ct.models.MLModel(str(args.model), compute_units=ct.ComputeUnit.CPU_ONLY)
        image = np.random.default_rng(19).random((1,3,392,518), dtype=np.float32)
        out = model.predict({'image': image})
        add('coreml_random_seed19_stride8', out['points'][0,::8,::8].copy(),
            out['mask'].reshape(392,518)[::8,::8].copy(), out['metric_scale'].reshape(-1)[0], 65.)
    dest = Path(__file__).resolve().parents[1] / 'swift/Tests/MoGePostprocessTests/Resources/moge.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(cases, allow_nan=False, separators=(',',':'))+'\n')
    print(f'{dest}: {len(cases)} cases, {dest.stat().st_size} bytes')


if __name__ == '__main__':
    main()
