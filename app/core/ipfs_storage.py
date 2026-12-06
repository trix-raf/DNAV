import os
from pathlib import Path
import requests


def parse_ipfs_api_url(multiaddr_or_url: str) -> str:
    """Mengonversi '/ip4/127.0.0.1/tcp/5001' menjadi 'http://127.0.0.1:5001'."""
    val = multiaddr_or_url.strip()
    if val.startswith("http://") or val.startswith("https://"):
        return val.rstrip("/")
    parts = [p for p in val.split("/") if p]
    if len(parts) >= 4 and parts[0] == "ip4" and parts[2] == "tcp":
        return f"http://{parts[1]}:{parts[3]}"
    return "http://127.0.0.1:5001"


class LocalIPFSClient:
    """Klien HTTP RPC untuk node IPFS Desktop / Kubo lokal."""

    def __init__(self):
        self.ipfs_base = parse_ipfs_api_url(os.getenv("IPFS_API_URL", "/ip4/127.0.0.1/tcp/5001"))

    def upload_file(self, file_path: Path) -> str:
        """Mengunggah file .dnav terenkripsi ke IPFS dan mengembalikan CID."""
        url = f"{self.ipfs_base}/api/v0/add?pin=true"
        with open(file_path, "rb") as f:
            resp = requests.post(url, files={"file": (file_path.name, f)}, timeout=30)
        resp.raise_for_status()
        return resp.json()["Hash"]

    def download_bytes(self, cid: str) -> bytes:
        """Mengunduh file .dnav dari IPFS langsung ke RAM (tanpa menyentuh disk)."""
        url = f"{self.ipfs_base}/api/v0/cat?arg={cid}"
        resp = requests.post(url, timeout=60)
        resp.raise_for_status()
        return resp.content

    def unpin_and_gc(self, cid: str) -> None:
        """Menghapus pin CID dari IPFS lokal dan menjalankan Garbage Collection."""
        requests.post(f"{self.ipfs_base}/api/v0/pin/rm?arg={cid}", timeout=15)
        requests.post(f"{self.ipfs_base}/api/v0/repo/gc", timeout=30)