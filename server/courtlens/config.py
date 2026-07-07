from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
CLIPS_DIR = DATA_DIR / "clips"
WEIGHTS_DIR = DATA_DIR / "weights"
DB_PATH = DATA_DIR / "courtlens.sqlite"

WEB_DIST = REPO_ROOT / "web" / "dist"


def clip_dir(clip_id: str) -> Path:
    return CLIPS_DIR / clip_id


def ensure_dirs() -> None:
    for d in (DATA_DIR, CLIPS_DIR, WEIGHTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
