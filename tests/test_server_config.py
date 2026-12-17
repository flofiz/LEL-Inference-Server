from pathlib import Path

import pytest


@pytest.fixture
def config(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from server_config import ROOT, load_engine_args

    return ROOT, load_engine_args


def test_server_toml_defaults_and_local_overrides(config, tmp_path):
    root, load = config
    (tmp_path / "server.toml").write_bytes((root / "server.toml").read_bytes())
    defaults = load(tmp_path, {})
    assert defaults["model"].endswith("/Qwen3.5-2B-17122026-sft-html-rswa2to1-w512-v3072-pbd-distill27b-10m-ase-tables-v6b")
    assert defaults["mtp_tokens"] == 3 and defaults["require_rswa"] is True
    assert defaults["max_num_seqs"] == 160
    assert defaults["max_model_len"] == 24576
    assert defaults["mm_encoder_attn_backend"] == "FLASH_ATTN"
    assert defaults["mm_processor_cache_gb"] == 0
    assert (defaults["patch_size"], defaults["max_patches"]) == (32, 3072)

    (tmp_path / "server.local.toml").write_text('[engine]\nmodel = "/new/model"\nmtp_tokens = 1\n')
    local = load(tmp_path, {})
    assert local["model"] == "/new/model" and local["mtp_tokens"] == 1
    assert local["limit_mm_per_prompt"] == {"image": 1, "video": 0}
    env = load(tmp_path, {"HTR_MODEL_PATH": "/systemd/override", "HTR_MTP_TOKENS": "3"})
    assert env["model"] == "/systemd/override" and env["mtp_tokens"] == 3

    with pytest.raises(FileNotFoundError):
        load(tmp_path, {"HTR_CONFIG_PATH": str(tmp_path / "missing.toml")})


@pytest.mark.parametrize(("key", "value", "expected"), [
    ("patch_size", 64, (64, 3072)),
    ("max_patches", 800, (32, 800)),
])
def test_preprocessing_only_override(config, tmp_path, key, value, expected):
    root, load = config
    (tmp_path / "server.toml").write_bytes((root / "server.toml").read_bytes())
    (tmp_path / "server.local.toml").write_text(f"[preprocessing]\n{key} = {value}\n")
    args = load(tmp_path, {})
    assert (args["patch_size"], args["max_patches"]) == expected
    assert args["mtp_tokens"] == 3


@pytest.mark.parametrize(("entry", "field"), [
    ("patch_size = 31", "patch_size"),
    ("max_patches = 0", "max_patches"),
    ("max_patches = true", "max_patches"),
])
def test_invalid_preprocessing_setting(config, tmp_path, entry, field):
    root, load = config
    (tmp_path / "server.toml").write_bytes((root / "server.toml").read_bytes())
    (tmp_path / "server.local.toml").write_text(f"[preprocessing]\n{entry}\n")
    with pytest.raises(ValueError, match=field):
        load(tmp_path, {})


def test_rswa_window_override_and_env(config, tmp_path):
    root, load = config
    (tmp_path / "server.toml").write_bytes((root / "server.toml").read_bytes())
    assert "rswa_window" not in load(tmp_path, {})

    (tmp_path / "server.local.toml").write_text("[engine]\nrswa_window = 256\n")
    assert load(tmp_path, {})["rswa_window"] == 256
    assert load(tmp_path, {"HTR_RSWA_WINDOW": "1024"})["rswa_window"] == 1024


@pytest.mark.parametrize("entry", [
    "rswa_window = 0",
    "rswa_window = -1",
    "rswa_window = true",
    'rswa_window = "512"',
])
def test_invalid_rswa_window_setting(config, tmp_path, entry):
    root, load = config
    (tmp_path / "server.toml").write_bytes((root / "server.toml").read_bytes())
    (tmp_path / "server.local.toml").write_text(f"[engine]\n{entry}\n")
    with pytest.raises(ValueError, match="rswa_window"):
        load(tmp_path, {})
