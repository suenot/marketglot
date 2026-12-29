"""Smoke test: extract every code cell from token_first_transformer.ipynb
(skipping `%pip` / `!pip` lines), inject small-size overrides after the config
cell, and run end-to-end in a subprocess using the current Python interpreter.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "token_first_transformer" / "token_first_transformer.ipynb"


def load_code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    blocks: list[str] = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = [
            line for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%pip", "!pip"))
        ]
        src = "\n".join(lines).strip()
        if src:
            blocks.append(src)
    return blocks


def main() -> None:
    parts = load_code_cells(NB_PATH)
    cfg_idx = next(i for i, block in enumerate(parts) if "CFG = {" in block)

    with tempfile.TemporaryDirectory(prefix="marketglot_smoke_tft_") as tmpdir:
        tmp = Path(tmpdir)
        override = f'''
DATA_DIR = Path({str(tmp / "data")!r})
MOCK_MONTHS = ["2024-01", "2024-02", "2024-03"]
MOCK_MINUTES_PER_MONTH = 2000
CFG["data"]["train_months"] = ["2024-01", "2024-01"]
CFG["data"]["val_months"] = ["2024-02", "2024-02"]
CFG["data"]["test_months"] = ["2024-03", "2024-03"]
CFG["training"]["epochs"] = 1
CFG["training"]["batch_size"] = 16
CFG["training"]["checkpoint_dir"] = {str(tmp / "ckpt")!r}
CFG["sequence"]["length"] = 32
CFG["sequence"]["target_horizon"] = 5
CFG["model"]["num_layers"] = 1
CFG["model"]["hidden_dim"] = 64
CFG["model"]["ffn_dim"] = 128
CFG["model"]["num_heads"] = 2
CFG["model"]["delta_emb_dim"] = 32
CFG["model"]["bucket_emb_dim"] = 8
ARTIFACTS_ROOT = Path({str(tmp / "artifacts")!r})
'''
        script_path = tmp / "smoke_tft.py"
        script_blocks = parts[:cfg_idx + 1] + [override] + parts[cfg_idx + 1:]
        script_path.write_text("\n\n".join(script_blocks) + "\n", encoding="utf-8")

        cmd = [sys.executable, str(script_path)]
        print("Running:", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        print("--- STDOUT ---")
        print(result.stdout)
        if result.stderr:
            print("--- STDERR ---")
            print(result.stderr[-4000:])
        print("exit code:", result.returncode)
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
