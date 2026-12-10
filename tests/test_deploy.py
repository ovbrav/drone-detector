import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "deploy_space", Path(__file__).parent.parent / "scripts" / "deploy_space.py"
)
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def test_stage_copies_app_files_and_writes_space_card(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    for rel in deploy.INCLUDE + ["examples/a.jpg"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    monkeypatch.setattr(deploy, "ROOT", root)
    out = tmp_path / "out"
    out.mkdir()
    files = deploy.stage(out, "ovbrav/drone-detector")
    assert "examples/a.jpg" in files
    card = (out / "README.md").read_text()
    assert card.startswith("---\n") and "sdk: gradio" in card and "app_file: app.py" in card
    assert (out / "models" / "drone-yolo26n-v2.pt").exists()


def test_stage_refuses_without_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    with pytest.raises(SystemExit):
        deploy.stage(tmp_path / "o", "x/y")
