"""Minimal model registry: versioned artifacts + metadata, with champion/challenger promotion.

models/
  v0001/  model.joblib  metadata.json
  v0002/  ...
  production -> text file containing the version currently served
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np

from .model import FraudModel


class ModelRegistry:
    def __init__(self, root: str | Path = "models") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name.startswith("v"))

    def register(self, model: FraudModel, metrics: dict, extra: dict | None = None, reference: np.ndarray | None = None) -> str:
        """Store a model version. ``reference``: a sample of training features kept for drift monitoring."""
        version = f"v{len(self.versions()) + 1:04d}"
        d = self.root / version
        d.mkdir()
        joblib.dump(model, d / "model.joblib")
        if reference is not None:
            np.save(d / "reference_features.npy", reference)
        meta = {
            "version": version,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "kind": model.kind,
            "threshold": model.threshold,
            "features": model.features,
            "metrics": metrics,
            "artifact_sha256": hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest(),
            "git_commit": _git_sha(),
            **(extra or {}),
        }
        (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        return version

    def reference(self, version: str | None = None) -> np.ndarray | None:
        p = self.root / (version or self.production() or "") / "reference_features.npy"
        return np.load(p) if p.is_file() else None

    def metadata(self, version: str) -> dict:
        return json.loads((self.root / version / "metadata.json").read_text())

    def load(self, version: str | None = None) -> tuple[FraudModel, dict]:
        version = version or self.production()
        if version is None:
            raise FileNotFoundError(f"no production model in {self.root}/ — run `fraudlens train` first")
        return joblib.load(self.root / version / "model.joblib"), self.metadata(version)

    def production(self) -> str | None:
        p = self.root / "production"
        return p.read_text().strip() if p.exists() else None

    def promote(self, version: str) -> None:
        if version not in self.versions():
            raise ValueError(f"unknown version {version}")
        (self.root / "production").write_text(version)

    def promote_if_better(self, version: str, metric: str = "pr_auc", min_gain: float = 0.0) -> tuple[bool, str]:
        """Champion/challenger: promote the challenger only if it beats production on the same metric."""
        champion = self.production()
        if champion is None:
            self.promote(version)
            return True, f"{version} promoted (no previous production model)"
        new, old = self.metadata(version)["metrics"][metric], self.metadata(champion)["metrics"][metric]
        if new > old + min_gain:
            self.promote(version)
            return True, f"{version} promoted: {metric} {old:.4f} → {new:.4f}"
        return False, f"{version} kept as challenger: {metric} {new:.4f} ≤ production {champion} {old:.4f}"


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None
