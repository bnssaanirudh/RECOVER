from __future__ import annotations
from pathlib import Path
import json, os, pickle, hashlib
import pandas as pd

class RunStore:
    """Persistent experiment store. In Colab this should point to Google Drive."""
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_json(self, rel: str, obj):
        p = self.path(rel)
        p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
        return p

    def load_json(self, rel: str, default=None):
        p = self.path(rel)
        if not p.exists():
            return default
        return json.loads(p.read_text(encoding="utf-8"))

    def save_pickle(self, rel: str, obj):
        p = self.path(rel)
        with p.open("wb") as f:
            pickle.dump(obj, f)
        return p

    def load_pickle(self, rel: str, default=None):
        p = self.path(rel)
        if not p.exists():
            return default
        with p.open("rb") as f:
            return pickle.load(f)

    def save_frame(self, rel: str, df: pd.DataFrame):
        p = self.path(rel)
        if p.suffix.lower() == ".parquet":
            df.to_parquet(p, index=False)
        else:
            df.to_csv(p, index=False)
        return p

    def load_frame(self, rel: str):
        p = self.path(rel)
        if p.suffix.lower() == ".parquet":
            return pd.read_parquet(p)
        return pd.read_csv(p)

    def exists(self, rel: str) -> bool:
        return self.path(rel).exists()

    def mark_done(self, stage: str, payload=None):
        return self.save_json(f"status/{stage}.done.json", payload or {"done": True})

    def is_done(self, stage: str) -> bool:
        return self.exists(f"status/{stage}.done.json")

    def manifest(self):
        rows = []
        for p in self.root.rglob("*"):
            if p.is_file():
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for block in iter(lambda: f.read(1024*1024), b""):
                        h.update(block)
                rows.append({
                    "path": str(p.relative_to(self.root)),
                    "bytes": p.stat().st_size,
                    "sha256": h.hexdigest()
                })
        return rows

def default_store_root(project_name="RECOVER_MTS"):
    """Uses Drive if mounted; otherwise a local runs folder."""
    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        return drive / project_name
    return Path.cwd() / "runs" / project_name
