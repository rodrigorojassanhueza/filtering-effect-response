"""Tests for output documentation generation script."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCRIPT_PATH = PROJECT_ROOT / "scripts" / "documentation" / "24_document_project_outputs.py"


@pytest.fixture
def synthetic_workspace(tmp_path: Path):
    """Create synthetic outputs and canonical data/index workspace."""
    outputs_dir = tmp_path / "outputs"
    data_index_dir = tmp_path / "data" / "index"
    docs_dir = tmp_path / "docs" / "outputs"
    manifest_dir = outputs_dir / "output_documentation"
    
    outputs_dir.mkdir(parents=True)
    data_index_dir.mkdir(parents=True)
    
    # Create some dummy directories
    (outputs_dir / "database_replication_comparison").mkdir()
    (outputs_dir / "unknown_weird_folder").mkdir()
    (outputs_dir / "run_configs").mkdir()
    
    # Create dummy index files
    (data_index_dir / "master_record_index.csv").touch()
    
    return {
        "root": tmp_path,
        "outputs": outputs_dir,
        "data_index": data_index_dir,
        "docs": docs_dir,
        "manifest": manifest_dir
    }


def test_documentation_script_execution(synthetic_workspace):
    """Test that the documentation script runs on a synthetic structure."""
    if not SCRIPT_PATH.exists():
        pytest.skip("Documentation script not yet implemented")
        
    ws = synthetic_workspace
    
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--outputs-dir", str(ws["outputs"]),
        "--data-index-dir", str(ws["data_index"]),
        "--docs-output-dir", str(ws["docs"]),
        "--manifest-output-dir", str(ws["manifest"]),
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Script failed with output:\n{result.stderr}"
    
    # 2. Generates output_directory_manifest.csv
    dir_manifest = ws["manifest"] / "output_directory_manifest.csv"
    assert dir_manifest.exists()
    df_dir = pd.read_csv(dir_manifest)
    
    # 5. Classifies unknown folders
    unknown_rows = df_dir[df_dir["path"] == "outputs/unknown_weird_folder"]
    assert len(unknown_rows) == 1
    assert "unknown_needs_review" in unknown_rows.iloc[0]["output_category"]
    
    # 3. Generates output_milestone_manifest.csv
    assert (ws["manifest"] / "output_milestone_manifest.csv").exists()
    
    # 4. Generates output_directory_catalog.md
    assert (ws["docs"] / "output_directory_catalog.md").exists()
    
    # 8. milestone3_output_plan.md is explicitly historical/deprecated.
    plan_path = ws["docs"] / "milestone3_output_plan.md"
    assert plan_path.exists()
    plan_text = plan_path.read_text()
    assert "deprecated" in plan_text
    assert "README.md" in plan_text
    
    # Check that dummy original files were not deleted
    assert (ws["outputs"] / "database_replication_comparison").exists()
