from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
INSTALLED_ASSET_DIR = Path(sys.prefix) / "share" / "vap"
ASSET_DIR = (
    APP_DIR
    if (APP_DIR / "public" / "index.html").is_file()
    and (APP_DIR / "example-config.json").is_file()
    else INSTALLED_ASSET_DIR
)
VAP_HOME = Path(os.getenv("VAP_HOME", "~/.vap")).expanduser().resolve()
VAP_BIN_DIR = VAP_HOME / "bin"
VAP_LOGS_DIR = VAP_HOME / "logs"
VAP_TMP_DIR = VAP_HOME / "tmp"
VAP_VENV_DIR = VAP_HOME / "venv"
VAP_TEMP_CONFIG_DIR = VAP_TMP_DIR / "configs"
VAP_CONFIG_PATH = VAP_HOME / "config.json"
VAP_ACTIVE_RUN_PATH = VAP_HOME / "active-run.json"
VAP_PERFETTO_HOME = VAP_HOME / "perfetto-home"
VAP_CACHE_DIR = VAP_HOME / "cache"


def validate_runtime_assets() -> None:
    required = (
        ASSET_DIR / "public" / "index.html",
        ASSET_DIR / "public" / "launch.html",
        ASSET_DIR / "public" / "launch.js",
        ASSET_DIR / "public" / "launch.css",
        ASSET_DIR / "public" / "favicon.svg",
        ASSET_DIR / "public" / "workspace.html",
        ASSET_DIR / "public" / "workspace.js",
        ASSET_DIR / "public" / "library.js",
        ASSET_DIR / "public" / "workspace.css",
        ASSET_DIR / "public" / "scaling.js",
        ASSET_DIR / "public" / "decisions.js",
        ASSET_DIR / "public" / "events.js",
        ASSET_DIR / "public" / "diagnostics.js",
        ASSET_DIR / "public" / "critical.js",
        ASSET_DIR / "public" / "kernel-gap.js",
        ASSET_DIR / "public" / "shell.css",
        ASSET_DIR / "public" / "console.js",
        ASSET_DIR / "example-config.json",
        ASSET_DIR / "uninstall.sh",
        ASSET_DIR / "skills" / "TorchProfilerTraceSkill" / "queries.yaml",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            "VAP runtime assets are missing; reinstall VAP from a complete package: "
            + ", ".join(missing)
        )


def ensure_vap_home() -> None:
    private_paths = {VAP_HOME, VAP_TMP_DIR, VAP_TEMP_CONFIG_DIR}
    for path in (
        VAP_HOME,
        VAP_BIN_DIR,
        VAP_LOGS_DIR,
        VAP_TMP_DIR,
        VAP_TEMP_CONFIG_DIR,
        VAP_PERFETTO_HOME,
        VAP_CACHE_DIR,
    ):
        mode = 0o700 if path in private_paths else 0o755
        path.mkdir(parents=True, exist_ok=True, mode=mode)
        if path in private_paths:
            path.chmod(0o700)


def resolve_under_vap_home(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = VAP_HOME / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(VAP_HOME):
        raise ValueError("Path must be under VAP_HOME")
    return resolved
