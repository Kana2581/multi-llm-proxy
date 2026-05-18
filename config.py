import os
import re
import yaml
from typing import Optional

_config: dict = {}


def _expand_provider_groups(cfg: dict) -> None:
    groups = cfg.pop("provider_groups", {})
    models = cfg.setdefault("models", {})
    for group_fields in groups.values():
        model_list = group_fields.pop("models", [])
        base = dict(group_fields)
        for name in model_list:
            entry = {**base, "model": name}
            if name in models:
                entry.update(models[name])
            models[name] = entry
    for name, conf in models.items():
        conf.setdefault("model", name)


def load_config(path: str = "config.yaml") -> dict:
    global _config
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    raw = re.sub(r"\$\{([^}]+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), raw)
    _config = yaml.safe_load(raw)
    _expand_provider_groups(_config)
    return _config


def get_config() -> dict:
    return _config


def get_model_config(model_name: str) -> Optional[dict]:
    return _config.get("models", {}).get(model_name)


def get_port() -> int:
    return _config.get("port", 8080)
