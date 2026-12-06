import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from shared_config import VaultPaths
VaultPaths.init_all_dirs()

# Langsung tahu lokasi app/data/models dari .env!
target_onnx = VaultPaths.MODELS_DIR / f"transformer_{weights_sha256[:16]}.onnx"
manifest_file = VaultPaths.ACTIVE_MANIFEST_PATH