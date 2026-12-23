from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

@dataclass
class ConfigBundle:
    raw: Dict[str, Any]

    @property
    def training(self) -> Dict[str, Any]:
        return self.raw.get("training", {})

    @property
    def precision(self) -> Dict[str, Any]:
        return self.raw.get("precision", {})

    @property
    def qlora(self) -> Dict[str, Any]:
        return self.raw.get("qlora", {})

    @property
    def optimizer(self) -> Dict[str, Any]:
        return self.raw.get("optimizer", {})

    @property
    def scheduler(self) -> Dict[str, Any]:
        return self.raw.get("scheduler", {})

    @property
    def save(self) -> Dict[str, Any]:
        return self.raw.get("save", {})

def load_yaml(path: str | Path) -> ConfigBundle:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return ConfigBundle(raw=data)
