"""
End-to-end smoke tests: generate sample data, run the pipeline, load the dashboard.

Each test session works on a throw-away copy of the project, so your real
data/ and output/ folders are never touched.
"""
import json
import os
import shutil
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPY_IGNORE = shutil.ignore_patterns(".git", "venv", "data", "output", "__pycache__", "tests")


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    """Copy of the project with sample data generated and the pipeline run once."""
    dst = tmp_path_factory.mktemp("geogreen") / "project"
    shutil.copytree(ROOT, dst, ignore=COPY_IGNORE)
    env = {**os.environ, "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, "generate_dummy_data.py"], cwd=dst, env=env,
                   check=True, capture_output=True, timeout=300)
    run = subprocess.run([sys.executable, "src/main.py"], cwd=dst, env=env,
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    return dst


EXPECTED_OUTPUTS = [
    "ndvi_map.png", "ndwi_map.png", "classification_map_rulebased.png",
    "ml_landcover_map.png", "fused_landcover_map.png", "recommendation_map.png",
    "rgb_composite.png", "recommendations.csv", "summary_statistics.txt",
    "run_metadata.json",
]


def test_pipeline_writes_all_outputs(project):
    out = project / "output"
    missing = [f for f in EXPECTED_OUTPUTS if not (out / f).exists()]
    assert not missing, f"missing outputs: {missing}"


def test_recommendations_csv_is_sane(project):
    df = pd.read_csv(project / "output" / "recommendations.csv", keep_default_na=False, na_values=[""])
    assert len(df) == 100  # 500x500 sample image / 50px grid
    assert {"zone_id", "priority", "recommendation", "dominant_class_label"} <= set(df.columns)
    assert set(df["priority"]) <= {"High", "Medium", "Low", "None"}
    assert df["mean_ndvi"].between(-1, 1).all()


def test_run_metadata(project):
    meta = json.loads((project / "output" / "run_metadata.json").read_text())
    assert meta["image_height"] == 500 and meta["image_width"] == 500
    assert meta["grid_size"] == 50
    assert meta["mode"] == "ml"
    # sample data spans the Sehore bbox (0.3 x 0.2 deg) ~ 680 km2
    assert 600 < meta["area_km2"] < 760
    assert meta["bounds_wgs84"]["west"] == pytest.approx(76.9)


def test_missing_data_exits_with_error(tmp_path):
    dst = tmp_path / "empty"
    shutil.copytree(ROOT, dst, ignore=COPY_IGNORE)
    run = subprocess.run([sys.executable, "src/main.py"], cwd=dst,
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert run.returncode == 1
    assert "generate_dummy_data.py" in run.stdout


def test_dashboard_renders_without_exceptions(project, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(project)
    at = AppTest.from_file(str(project / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]

    html = " ".join(m.value for m in at.markdown)
    assert "0.0M" not in html          # regression: trees//1_000_000 floor division
    assert "317 km²" not in html       # regression: area hardcoded from an old run
    assert "Zones Need Intervention" in html


def test_dashboard_keeps_none_priority(project):
    """Regression: pandas read priority "None" as NaN, dropping no-intervention zones."""
    app_src = (project / "app.py").read_text(encoding="utf-8")
    call = 'pd.read_csv(rec_csv, keep_default_na=False, na_values=[""])'
    assert call in app_src
    df = pd.read_csv(project / "output" / "recommendations.csv", keep_default_na=False, na_values=[""])
    assert not df["priority"].isna().any()
    assert (df["priority"] == "None").sum() > 0
    # the default reader really does lose them — this is what the app used to do
    assert pd.read_csv(project / "output" / "recommendations.csv")["priority"].isna().any()


def test_fmt_count():
    sys.path.insert(0, ROOT)
    import ast
    src = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "fmt_count")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "app.py", "exec"), ns)
    fmt = ns["fmt_count"]
    assert fmt(950) == "950"
    assert fmt(520_000) == "520K"
    assert fmt(14_100_000) == "14.1M"
    assert fmt(None) == "0"
