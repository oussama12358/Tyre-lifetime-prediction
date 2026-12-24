"""End-to-end: scripts run on a tiny dataset in a temp directory (fast mode)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_generate_data_script(tmp_path):
    out = tmp_path / "d.csv.gz"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_data.py"), "--n-records", "600", "--output", str(out), "--mode", "fast"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr + r.stdout
    assert out.exists()


def test_dashboard_pages_import_without_models():
    from streamlit.testing.v1 import AppTest
    for p in ["Home.py", "pages/6_Technical_Documentation.py"]:
        at = AppTest.from_file(str(ROOT / "app" / p), default_timeout=60).run()
        assert not at.exception, at.exception


def test_config_paths_exist():
    for rel in ["config/config.yaml", "config/physics_parameters.yaml", "scripts/train.py", "scripts/evaluate.py", "app/Home.py"]:
        assert (ROOT / rel).exists(), rel
