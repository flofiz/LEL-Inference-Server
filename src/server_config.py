"""Read versioned engine defaults and optional host-specific overrides."""

import os
from pathlib import Path
import tomllib

from processing.image_config import image_settings

ROOT = Path(__file__).resolve().parents[1]


def _read_config(path):
    with path.open("rb") as file:
        config = tomllib.load(file)
    for section in ("engine", "preprocessing"):
        if section in config and not isinstance(config[section], dict):
            raise ValueError(f"[{section}] must be a TOML table in {path}")
    return config


def load_engine_args(root=ROOT, environ=None):
    env = os.environ if environ is None else environ
    defaults = _read_config(root / "server.toml")
    if "engine" not in defaults:
        raise ValueError("Missing [engine] table in server.toml")
    args = defaults["engine"]
    preprocessing = defaults.get("preprocessing", {})
    local = env.get("HTR_CONFIG_PATH")
    override = Path(local).expanduser() if local else root / "server.local.toml"
    if local or override.exists():
        local_config = _read_config(override)
        args.update(local_config.get("engine", {}))
        preprocessing.update(local_config.get("preprocessing", {}))

    if "HTR_MODEL_PATH" in env:
        args["model"] = env["HTR_MODEL_PATH"]
    if "HTR_REQUIRE_RSWA" in env:
        args["require_rswa"] = env["HTR_REQUIRE_RSWA"] != "0"
    if "HTR_RSWA_WINDOW" in env:
        args["rswa_window"] = int(env["HTR_RSWA_WINDOW"])
    if "HTR_MTP_TOKENS" in env:
        args["mtp_tokens"] = int(env["HTR_MTP_TOKENS"])
    if "HTR_ENABLE_THINKING" in env:
        args["enable_thinking"] = env["HTR_ENABLE_THINKING"] == "1"

    if not isinstance(args.get("model"), str) or not args["model"].strip():
        raise ValueError("The [engine] model must be a checkpoint path or model name")
    for flag in ("require_rswa", "enable_thinking"):
        if type(args.get(flag)) is not bool:
            raise ValueError(f"[engine] {flag} must be a TOML boolean")
    if "rswa_window" in args and (type(args["rswa_window"]) is not int or args["rswa_window"] < 1):
        raise ValueError("[engine] rswa_window must be a positive integer")
    if type(args.get("mtp_tokens")) is not int or args["mtp_tokens"] not in (1, 3):
        raise ValueError("[engine] mtp_tokens must be 1 or 3")
    args.setdefault("standard_mtp", "Qwen3.5" in args["model"])
    args.update(image_settings("qwen35", **preprocessing))
    return args
