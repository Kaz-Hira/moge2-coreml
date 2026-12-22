"""Per-model export CLI contract. Inspectable without a conversion environment."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('export_moge_coreml', ROOT / 'scripts/export_moge_coreml.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_default_export_unchanged():
    args = module.parse_args([])
    assert args.model == 'Ruicheng/moge-2-vits-normal'
    assert args.tokens == 1200
    assert args.precisions == ['fp32', 'fp16']
    assert args.package_name == 'moge_{precision}.mlpackage'
    assert args.palettize_bits is None


@pytest.mark.parametrize('model', ['Ruicheng/moge-2-vitb-normal', 'Ruicheng/moge-2-vitl'])
def test_postscan_model_and_package(model):
    args = module.parse_args(['--model', model, '--revision', 'revision', '--precisions', 'fp16',
                              '--package-name', 'landscape.mlpackage', '--palettize-bits', '6'])
    assert args.model == model
    assert args.revision == 'revision'
    assert args.precisions == ['fp16']
    assert args.package_name == 'landscape.mlpackage'
    assert args.palettize_bits == 6


def test_unsupported_palette_rejected():
    with pytest.raises(SystemExit):
        module.parse_args(['--palettize-bits', '3'])
