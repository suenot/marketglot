from common.config import REPO_ROOT, data_root, load_config


def test_data_root_defaults_to_the_repository_folder(monkeypatch):
    monkeypatch.delenv("MARKETGLOT_DATA", raising=False)
    assert data_root() == REPO_ROOT / "data"
    assert (REPO_ROOT / "pyproject.toml").exists()


def test_config_without_data_dir_uses_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKETGLOT_DATA", str(tmp_path / "candles"))
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  symbol: BTCUSDT\n")
    assert load_config(path)["data"]["data_dir"] == str(tmp_path / "candles")


def test_explicit_data_dir_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKETGLOT_DATA", "/elsewhere")
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  data_dir: mine\n")
    assert load_config(path)["data"]["data_dir"] == "mine"


def test_config_without_a_data_section_is_left_alone(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  dim: 8\n")
    assert load_config(path) == {"model": {"dim": 8}}
