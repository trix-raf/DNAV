import time
import sqlite3
import hashlib
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization


class SQLiteVaultLedger:
    """
    Buku besar integritas lokal berbasis SQLite + Tandatangan Kriptografi Ed25519
    (Pengganti Smart Contract tanpa memerlukan dompet kripto/gas fee).
    """

    def __init__(self, db_path: Path, keystore_dir: Path):
        self.db_path = db_path
        self.key_path = keystore_dir / "signing_ed25519.key"
        self._signing_key = self._load_or_create_signing_key()
        self._init_db()

    def _load_or_create_signing_key(self) -> Ed25519PrivateKey:
        if self.key_path.exists():
            raw = self.key_path.read_bytes()
            return Ed25519PrivateKey.from_private_bytes(raw)
        priv = Ed25519PrivateKey.generate()
        raw = priv.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        self.key_path.write_bytes(raw)
        return priv

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audio_records (
                    record_id TEXT PRIMARY KEY,
                    source_filename TEXT NOT NULL,
                    ipfs_cid TEXT,
                    raw_audio_hash TEXT NOT NULL,
                    model_weights_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    ed25519_signature TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _sign_payload(
        self,
        record_id: str,
        ipfs_cid: str,
        raw_audio_hash: str,
        model_weights_hash: str,
        created_at: int,
        is_active: int,
    ) -> str:
        msg = f"{record_id}|{ipfs_cid}|{raw_audio_hash}|{model_weights_hash}|{created_at}|{is_active}".encode("utf-8")
        return self._signing_key.sign(msg).hex()

    def register_record(
        self,
        source_filename: str,
        ipfs_cid: str,
        raw_audio_hash: str,
        model_weights_hash: str,
    ) -> str:
        created_at = int(time.time())
        record_id = hashlib.sha256(f"{raw_audio_hash}:{ipfs_cid}:{created_at}".encode("utf-8")).hexdigest()[:24]
        sig = self._sign_payload(record_id, ipfs_cid, raw_audio_hash, model_weights_hash, created_at, 1)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO audio_records
                (record_id, source_filename, ipfs_cid, raw_audio_hash, model_weights_hash, created_at, is_active, ed25519_signature)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (record_id, source_filename, ipfs_cid, raw_audio_hash, model_weights_hash, created_at, sig),
            )
            conn.commit()
        return record_id

    def get_and_verify_record(self, record_id: str) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT record_id, source_filename, ipfs_cid, raw_audio_hash, model_weights_hash,
                       created_at, is_active, ed25519_signature
                FROM audio_records WHERE record_id = ?
                """,
                (record_id,),
            ).fetchone()

        if row is None:
            raise KeyError(f"Record ID '{record_id}' tidak ditemukan di SQLite.")

        rec_id, fname, cid, raw_h, model_h, ts, is_active, sig_hex = row
        msg = f"{rec_id}|{cid or ''}|{raw_h}|{model_h}|{ts}|{is_active}".encode("utf-8")
        pub_key = self._signing_key.public_key()
        pub_key.verify(bytes.fromhex(sig_hex), msg)  # Melempar InvalidSignature jika DB dimanipulasi

        return {
            "record_id": rec_id,
            "source_filename": fname,
            "ipfs_cid": cid,
            "raw_audio_hash": raw_h,
            "model_weights_hash": model_h,
            "created_at": ts,
            "is_active": bool(is_active),
        }

    def list_active_records(self) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT record_id, source_filename, ipfs_cid, created_at
                FROM audio_records WHERE is_active = 1 ORDER BY created_at DESC
                """
            ).fetchall()
        return [
            {"record_id": r[0], "source_filename": r[1], "ipfs_cid": r[2], "created_at": r[3]}
            for r in rows
        ]

    def revoke_record(self, record_id: str) -> str | None:
        rec = self.get_and_verify_record(record_id)
        old_cid = rec["ipfs_cid"]
        new_sig = self._sign_payload(
            record_id, "", rec["raw_audio_hash"], rec["model_weights_hash"], rec["created_at"], 0
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE audio_records
                SET ipfs_cid = '', is_active = 0, ed25519_signature = ?
                WHERE record_id = ?
                """,
                (new_sig, record_id),
            )
            conn.commit()
        return old_cid