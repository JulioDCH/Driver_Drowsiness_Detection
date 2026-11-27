import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
@pytest.mark.skipif(not (WEB / "data.js").exists(), reason="web/data.js not generated")
def test_browser_model_matches_keras():
    result = subprocess.run(
        ["node", str(WEB / "verify.js")], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
