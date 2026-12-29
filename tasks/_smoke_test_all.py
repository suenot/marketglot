"""Smoke-test every Colab and Kaggle notebook end-to-end.

For each notebook:
  1. Read the .ipynb.
  2. Concatenate every code cell (skipping `%pip` / `!pip` lines).
  3. Inject tiny mock-data overrides right after the configuration cell.
  4. Execute with the active Python interpreter (with `marketglot` installed).
  5. Assert exit code 0.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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


def inject_after(blocks: list[str], marker: str, override: str) -> str:
    idx = next(i for i, block in enumerate(blocks) if marker in block)
    combined = blocks[:idx + 1] + [override] + blocks[idx + 1:]
    return "\n\n".join(combined) + "\n"


def run(tag: str, script: str, tmpdir: Path) -> None:
    script_path = tmpdir / f"_smoke_{tag}.py"
    script_path.write_text(script, encoding="utf-8")
    print(f"\n===== {tag} =====")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    print("--- stdout (tail) ---")
    print("\n".join(result.stdout.splitlines()[-30:]))
    if result.returncode != 0:
        print("--- stderr (tail) ---")
        print("\n".join(result.stderr.splitlines()[-50:]))
        print(f"[FAIL] {tag} exit={result.returncode}")
        sys.exit(result.returncode)
    print(f"[OK] {tag}")


def smoke_token_first_transformer(tmpdir: Path) -> None:
    nb = ROOT / "token_first_transformer" / "token_first_transformer.ipynb"
    parts = load_code_cells(nb)
    override = f'''
USE_MOCK_DATA = True
DATA_DIR = Path({str(tmpdir / "tft_data")!r})
MOCK_MINUTES_PER_MONTH = 2000
MOCK_MONTHS = ["2024-01", "2024-02", "2024-03"]
CFG["data"]["train_months"] = ["2024-01", "2024-01"]
CFG["data"]["val_months"] = ["2024-02", "2024-02"]
CFG["data"]["test_months"] = ["2024-03", "2024-03"]
CFG["sequence"]["length"] = 32
CFG["sequence"]["target_horizon"] = 5
CFG["training"]["batch_size"] = 16
CFG["training"]["epochs"] = 1
CFG["training"]["checkpoint_dir"] = {str(tmpdir / "tft_ckpt")!r}
CFG["model"]["hidden_dim"] = 64
CFG["model"]["num_layers"] = 1
CFG["model"]["ffn_dim"] = 128
CFG["model"]["num_heads"] = 2
CFG["model"]["delta_emb_dim"] = 32
CFG["model"]["bucket_emb_dim"] = 8
ARTIFACTS_ROOT = Path({str(tmpdir / "tft_artifacts")!r})
'''
    run("token_first_transformer", inject_after(parts, "CFG = {", override), tmpdir)


def smoke_indicator_tokenizer(tmpdir: Path) -> None:
    nb = ROOT / "indicator_tokenizer" / "indicator_tokenizer.ipynb"
    parts = load_code_cells(nb)
    override = f'''
USE_MOCK_DATA = True
DATA_DIR = Path({str(tmpdir / "ind_data")!r})
MOCK_MINUTES_PER_MONTH = 2000
MOCK_MONTHS = ["2024-01", "2024-02"]
TRAIN_MONTHS = ("2024-01", "2024-02")
BOUNDARIES_DIR = Path({str(tmpdir / "ind_boundaries")!r})
ARTIFACTS_ROOT = Path({str(tmpdir / "ind_artifacts")!r})
'''
    run("indicator_tokenizer", inject_after(parts, "BOUNDARIES_DIR", override), tmpdir)


def smoke_late_fusion(tmpdir: Path, rel_path: str, tag: str) -> None:
    nb = ROOT / rel_path
    parts = load_code_cells(nb)
    override = f'''
USE_MOCK_DATA = True
DATA_DIR = Path({str(tmpdir / f"{tag}_data")!r})
MOCK_MINUTES_PER_MONTH = 2500
MOCK_MONTHS = ["2024-01", "2024-02", "2024-03"]
CFG["data"]["train_months"] = ["2024-01", "2024-01"]
CFG["data"]["val_months"] = ["2024-02", "2024-02"]
CFG["data"]["test_months"] = ["2024-03", "2024-03"]
CFG["sequence"]["length"] = 32
CFG["sequence"]["target_horizon"] = 5
CFG["training"]["batch_size"] = 16
CFG["training"]["epochs_a"] = 1
CFG["training"]["epochs_b"] = 1
CFG["training"]["epochs_meta"] = 2
CFG["training"]["checkpoint_dir"] = {str(tmpdir / f"{tag}_ckpt")!r}
CFG["model_a"]["hidden_dim"] = 64
CFG["model_a"]["num_layers"] = 1
CFG["model_a"]["ffn_dim"] = 128
CFG["model_a"]["num_heads"] = 2
CFG["model_a"]["delta_emb_dim"] = 32
CFG["model_a"]["bucket_emb_dim"] = 8
CFG["model_b"]["hidden_dim"] = 64
CFG["model_b"]["num_layers"] = 1
CFG["model_b"]["ffn_dim"] = 128
CFG["model_b"]["num_heads"] = 2
CFG["model_b"]["emb_dim"] = 8
ARTIFACTS_ROOT = Path({str(tmpdir / f"{tag}_artifacts")!r})
'''
    run(tag, inject_after(parts, "CFG = {", override), tmpdir)


def smoke_multimodal(tmpdir: Path) -> None:
    nb = ROOT / "multimodal_encoder" / "multimodal_encoder.ipynb"
    parts = load_code_cells(nb)
    override = f'''
USE_MOCK_DATA = True
DATA_DIR = Path({str(tmpdir / "mm_data")!r})
MOCK_MINUTES_PER_MONTH = 2500
MOCK_MONTHS = ["2024-01", "2024-02", "2024-03"]
CFG["data"]["train_months"] = ["2024-01", "2024-01"]
CFG["data"]["val_months"] = ["2024-02", "2024-02"]
CFG["data"]["test_months"] = ["2024-03", "2024-03"]
CFG["sequence"]["length"] = 32
CFG["sequence"]["target_horizon"] = 5
CFG["training"]["batch_size"] = 16
CFG["training"]["epochs"] = 1
CFG["training"]["checkpoint_dir"] = {str(tmpdir / "mm_ckpt")!r}
CFG["model"]["candle"]["proj_dim"] = 32
CFG["model"]["candle"]["delta_emb_dim"] = 32
CFG["model"]["candle"]["bucket_emb_dim"] = 8
CFG["model"]["indicator"]["proj_dim"] = 32
CFG["model"]["indicator"]["emb_dim"] = 8
CFG["model"]["fusion"]["hidden_dim"] = 64
CFG["model"]["fusion"]["num_layers"] = 1
CFG["model"]["fusion"]["ffn_dim"] = 128
CFG["model"]["fusion"]["num_heads"] = 2
ARTIFACTS_ROOT = Path({str(tmpdir / "mm_artifacts")!r})
'''
    run("multimodal_encoder", inject_after(parts, "CFG = {", override), tmpdir)


def smoke_moe(tmpdir: Path) -> None:
    nb = ROOT / "moe_trading_agent" / "moe_trading_agent.ipynb"
    parts = load_code_cells(nb)
    override = f'''
USE_MOCK_DATA = True
DATA_DIR = Path({str(tmpdir / "moe_data")!r})
MOCK_MINUTES_PER_MONTH = 2500
MOCK_MONTHS = ["2024-01", "2024-02", "2024-03"]
CFG["data"]["train_months"] = ["2024-01", "2024-01"]
CFG["data"]["val_months"] = ["2024-02", "2024-02"]
CFG["data"]["test_months"] = ["2024-03", "2024-03"]
CFG["sequence"]["length"] = 32
CFG["sequence"]["target_horizon"] = 5
CFG["model"]["num_experts"] = 4
CFG["model"]["top_k"] = 2
CFG["model"]["num_layers"] = 1
CFG["model"]["num_heads"] = 2
CFG["model"]["dim"] = 256  # keep 256: model projections are 128 + 128
CFG["model"]["hidden_dim"] = 128
CFG["training"]["batch_size"] = 16
CFG["training"]["epochs"] = 1
CFG["training"]["checkpoint_dir"] = {str(tmpdir / "moe_ckpt")!r}
ARTIFACTS_ROOT = Path({str(tmpdir / "moe_artifacts")!r})
'''
    run("moe_trading_agent", inject_after(parts, "CFG = {", override), tmpdir)


def smoke_orderbook_kaggle(tmpdir: Path) -> None:
    nb = ROOT / "kaggle_notebooks" / "orderbook_encoder" / "orderbook_encoder.ipynb"
    parts = load_code_cells(nb)
    override = f'''
USE_MOCK_DATA = True
DEPTH = 5
MOCK_DAYS = ["2026-06-01", "2026-06-02", "2026-06-03"]
MOCK_TICKS_PER_DAY = 300
SAMPLES_DIR = Path({str(tmpdir / "ob_samples")!r})
ARTIFACTS_DIR = Path({str(tmpdir / "ob_artifacts")!r})
CFG["target"]["horizon_sec"] = 5
CFG["model"]["hidden_dims"] = [32, 16]
CFG["model"]["embedding_dim"] = 16
CFG["training"]["batch_size"] = 32
CFG["training"]["epochs"] = 1
'''
    run("kaggle_orderbook_encoder", inject_after(parts, "CFG = {", override), tmpdir)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="marketglot_smoke_") as tmp:
        tmpdir = Path(tmp)
        smoke_token_first_transformer(tmpdir)
        smoke_indicator_tokenizer(tmpdir)
        smoke_late_fusion(tmpdir, "late_fusion_agent/late_fusion_agent.ipynb", "late_fusion_agent")
        smoke_late_fusion(
            tmpdir,
            "kaggle_notebooks/late_fusion_agent/late_fusion_agent.ipynb",
            "kaggle_late_fusion_agent",
        )
        smoke_multimodal(tmpdir)
        smoke_moe(tmpdir)
        smoke_orderbook_kaggle(tmpdir)
    print("\nALL SMOKE TESTS PASSED")
