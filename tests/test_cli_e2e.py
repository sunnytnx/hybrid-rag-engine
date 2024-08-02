import json
import subprocess
import sys
from pathlib import Path

from hybrid_rag.cli import main


def test_cli_searches_json_corpus(tmp_path: Path, capsys) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([
        {"doc_id": "a1", "text": "BM25 uses term frequency and IDF."},
        {"doc_id": "a2", "text": "Cooking pasta requires boiling water."},
    ]))
    assert main(["--corpus", str(corpus), "--query", "BM25 term frequency", "--top-k", "1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["citations"] == ["a1"]


def test_quickstart_script() -> None:
    proc = subprocess.run([sys.executable, "examples/quickstart.py"], text=True, capture_output=True)
    assert proc.returncode == 0
    assert "Citations:" in proc.stdout
