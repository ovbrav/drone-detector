import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "deploy_space", Path(__file__).parent.parent / "scripts" / "deploy_space.py"
)
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def _fake_web(root: Path) -> Path:
    for rel in deploy.REQUIRED + ["examples/example1.jpg", "package.json", "tests_js/x.test.mjs", ".DS_Store"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    return root


def test_stage_copies_site_and_writes_static_space_card(tmp_path):
    web = _fake_web(tmp_path / "web")
    out = tmp_path / "out"
    out.mkdir()
    files = deploy.stage(out, "ovbrav/drone-detector", web)
    assert "examples/example1.jpg" in files and "model/drone-yolo26n-v3.onnx" in files
    assert not any(f.startswith("tests_js") or f in ("package.json", ".DS_Store") for f in files)
    card = (out / "README.md").read_text()
    assert card.startswith("---\n") and "sdk: static" in card and "app_file: index.html" in card
    assert "cross-origin-embedder-policy: require-corp" in card


def test_stage_refuses_before_build(tmp_path):
    with pytest.raises(SystemExit):
        deploy.stage(tmp_path / "o", "x/y", tmp_path / "empty")
