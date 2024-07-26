import subprocess
import sys


def test_benchmark_script_runs() -> None:
    proc = subprocess.run([sys.executable, "benchmarks/compare_modes.py"], text=True, capture_output=True)
    assert proc.returncode == 0
    assert "recall_at_2" in proc.stdout
