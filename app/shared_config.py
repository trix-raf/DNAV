import os
from pathlib import Path
from dotenv import load_dotenv

# Selalu mencari file .env di root proyek (1 level di atas train/ dan app/)
PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"

if not ENV_PATH.exists():
    raise FileNotFoundError(
        f"File .env tidak ditemukan di {ENV_PATH}!\n"
        "Salin '.env.example' menjadi '.env' dan isi path folder train & app milikmu."
    )

load_dotenv(ENV_PATH)

def _require_path(env_key: str, default_rel: str) -> Path:
    raw_val = os.getenv(env_key)
    if raw_val and raw_val.strip():
        return Path(raw_val.strip()).expanduser().resolve()
    return (PROJECT_ROOT / default_rel).resolve()

class VaultPaths:
    # Path inti dari kedua direktori
    TRAIN_DIR = _require_path("TRAIN_DIR", "train")
    APP_DIR = _require_path("APP_DIR", "app")
    APP_DATA_DIR = _require_path("APP_DATA_DIR", "app/data")

    # Path training & dataset
    DATASET_RAW_DIR = _require_path("DATASET_RAW_DIR", "train/raw_audio")
    DATASET_TOKENS_DIR = _require_path("DATASET_TOKENS_DIR", "train/tokenized_rvq")
    CHECKPOINTS_DIR = _require_path("CHECKPOINTS_DIR", "train/checkpoints")

    # Sub-direktori otomatis di dalam app/data/
    MODELS_DIR = APP_DATA_DIR / "models"
    VAULT_DB_DIR = APP_DATA_DIR / "vault_db"
    KEYSTORE_DIR = APP_DATA_DIR / "keystore"
    STAGING_DIR = APP_DATA_DIR / "temp_encrypted"

    ACTIVE_MANIFEST_PATH = MODELS_DIR / "active_manifest.json"
    SQLITE_DB_PATH = VAULT_DB_DIR / "vault_index.db"

    @classmethod
    def init_all_dirs(cls):
        dirs = [
            cls.CHECKPOINTS_DIR,
            cls.MODELS_DIR,
            cls.VAULT_DB_DIR,
            cls.KEYSTORE_DIR,
            cls.STAGING_DIR,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)