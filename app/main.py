import os
import sys
import json
import struct
import getpass
import argparse
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
sys.path.extend([str(APP_DIR), str(ROOT_DIR)])

from shared_config import VaultPaths
from core.crypto_engine import VaultCryptoEngine, EncryptedChunk
from core.neural_codec import DeterministicNeuralAudioCodec
from core.fifo_player import RAMOnlyFIFOPlayer
from core.ipfs_storage import LocalIPFSClient
from core.vault_db import SQLiteVaultLedger

VaultPaths.init_all_dirs()

CONTAINER_MAGIC = b"DNAV0001"


def save_dnav_container(out_path: Path, salt: bytes, header_meta: dict, enc_chunks: list[EncryptedChunk]):
    meta_bytes = json.dumps(header_meta).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(CONTAINER_MAGIC)
        f.write(salt)
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(struct.pack("<I", len(enc_chunks)))
        for ch in enc_chunks:
            f.write(struct.pack("<II", ch.chunk_index, ch.num_frames))
            f.write(ch.nonce)
            f.write(struct.pack("<I", len(ch.ciphertext)))
            f.write(ch.ciphertext)


def parse_dnav_bytes(raw_bytes: bytes) -> tuple[bytes, dict, list[EncryptedChunk]]:
    offset = 0
    if raw_bytes[:8] != CONTAINER_MAGIC:
        raise ValueError("Format bukan kontainer DNAV yang valid!")
    offset += 8

    salt = raw_bytes[offset : offset + VaultCryptoEngine.SALT_SIZE]
    offset += VaultCryptoEngine.SALT_SIZE

    meta_len = struct.unpack("<I", raw_bytes[offset : offset + 4])[0]
    offset += 4
    header_meta = json.loads(raw_bytes[offset : offset + meta_len].decode("utf-8"))
    offset += meta_len

    num_chunks = struct.unpack("<I", raw_bytes[offset : offset + 4])[0]
    offset += 4

    chunks: list[EncryptedChunk] = []
    for _ in range(num_chunks):
        chunk_index, num_frames = struct.unpack("<II", raw_bytes[offset : offset + 8])
        offset += 8
        nonce = raw_bytes[offset : offset + VaultCryptoEngine.NONCE_SIZE]
        offset += VaultCryptoEngine.NONCE_SIZE
        ct_len = struct.unpack("<I", raw_bytes[offset : offset + 4])[0]
        offset += 4
        ciphertext = raw_bytes[offset : offset + ct_len]
        offset += ct_len
        chunks.append(
            EncryptedChunk(
                chunk_index=chunk_index,
                nonce=nonce,
                ciphertext=ciphertext,
                num_frames=num_frames,
            )
        )
    return salt, header_meta, chunks


def load_dnav_container(dnav_path: Path) -> tuple[bytes, dict, list[EncryptedChunk]]:
    return parse_dnav_bytes(dnav_path.read_bytes())


def _play_parsed_container(salt: bytes, header_meta: dict, enc_chunks: list[EncryptedChunk]):
    password = getpass.getpass("Masukkan kata sandi brankas untuk membuka audio: ")
    key_buf, _ = VaultCryptoEngine.derive_key_from_password(password, salt=salt)
    try:
        aad_base = json.dumps(header_meta, sort_keys=True).encode("utf-8")
        codec = DeterministicNeuralAudioCodec(
            models_dir=VaultPaths.MODELS_DIR,
            manifest_path=VaultPaths.ACTIVE_MANIFEST_PATH,
        )

        def chunk_stream_generator():
            for enc_ch in enc_chunks:
                comp_payload = VaultCryptoEngine.decrypt_chunk(
                    key=key_buf,
                    enc_chunk=enc_ch,
                    associated_data=aad_base,
                )
                yield codec.decode_to_pcm_chunk(
                    compressed_bytes=comp_payload,
                    num_frames=enc_ch.num_frames,
                    weights_sha256=header_meta["model_weights_sha256"],
                )

        player = RAMOnlyFIFOPlayer(
            sample_rate=header_meta.get("sample_rate", 44100),
            overlap_ms=header_meta.get("overlap_ms", 11),
            max_chunks=256,
            preroll_chunks=len(enc_chunks),
        )
        player.play_stream(chunk_stream_generator(), on_status=lambda msg: print(f"[Player] {msg}"))
    finally:
        VaultCryptoEngine.shred_key(key_buf)


def cmd_encode(args):
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"File audio tidak ditemukan: {input_path}")

    out_name = args.output or f"{input_path.stem}.dnav"
    out_path = VaultPaths.STAGING_DIR / out_name if not Path(out_name).is_absolute() else Path(out_name)

    password = getpass.getpass("Masukkan kata sandi brankas (Argon2id): ")
    key_buf, salt = VaultCryptoEngine.derive_key_from_password(password)

    try:
        print("[1/3] Memuat Frozen DAC & ONNX Transformer...")
        codec = DeterministicNeuralAudioCodec(
            models_dir=VaultPaths.MODELS_DIR,
            manifest_path=VaultPaths.ACTIVE_MANIFEST_PATH,
        )

        print(f"[2/3] Memotong audio & mengompresi token RVQ: {input_path.name}...")
        pcm_chunks, raw_pcm_bytes = codec.load_and_chunk_audio(input_path, overlap_ms=11)
        raw_audio_hash = VaultCryptoEngine.sha256_bytes(raw_pcm_bytes)

        header_meta = {
            "source_filename": input_path.name,
            "raw_audio_sha256": raw_audio_hash,
            "model_weights_sha256": codec.weights_sha256,
            "sample_rate": codec.sample_rate,
            "overlap_ms": 11,
        }
        aad_base = json.dumps(header_meta, sort_keys=True).encode("utf-8")

        enc_chunks: list[EncryptedChunk] = []
        total_comp_bytes = 0

        for idx, seg in enumerate(pcm_chunks):
            comp_bytes, num_frames = codec.encode_pcm_chunk(seg)
            total_comp_bytes += len(comp_bytes)
            enc_ch = VaultCryptoEngine.encrypt_chunk(
                key=key_buf,
                chunk_index=idx,
                compressed_payload=comp_bytes,
                num_frames=num_frames,
                associated_data=aad_base,
            )
            enc_chunks.append(enc_ch)
            print(f"   -> Chunk {idx + 1}/{len(pcm_chunks)} terenkripsi ({len(comp_bytes)} bytes)")

        save_dnav_container(out_path, salt, header_meta, enc_chunks)
        raw_kb = len(raw_pcm_bytes) / 1024.0
        comp_kb = total_comp_bytes / 1024.0
        print(f"\n[3/3] Selesai! Kontainer disimpan di : {out_path}")
        print(f"      Ukuran PCM mentah   : {raw_kb:.1f} KB")
        print(f"      Ukuran Terkompresi  : {comp_kb:.1f} KB (Rasio: {raw_kb / max(comp_kb, 1e-6):.2f}x)")
        print(f"      SHA-256 Audio Asli  : {raw_audio_hash}")
    finally:
        VaultCryptoEngine.shred_key(key_buf)


def cmd_play(args):
    dnav_path = Path(args.input)
    if not dnav_path.exists():
        dnav_path = VaultPaths.STAGING_DIR / args.input
    if not dnav_path.exists():
        raise FileNotFoundError(f"Kontainer .dnav tidak ditemukan: {dnav_path}")

    salt, header_meta, enc_chunks = load_dnav_container(dnav_path)
    _play_parsed_container(salt, header_meta, enc_chunks)


def cmd_publish(args):
    """Mengunggah .dnav ke IPFS lokal & mencatat CID + SHA-256 ke SQLite (bertandatangan Ed25519)."""
    dnav_path = Path(args.input)
    if not dnav_path.exists():
        dnav_path = VaultPaths.STAGING_DIR / args.input
    if not dnav_path.exists():
        raise FileNotFoundError(f"Kontainer .dnav tidak ditemukan: {dnav_path}")

    _, header_meta, _ = load_dnav_container(dnav_path)
    ipfs = LocalIPFSClient()
    ledger = SQLiteVaultLedger(VaultPaths.SQLITE_DB_PATH, VaultPaths.KEYSTORE_DIR)

    print(f"[1/2] Mengunggah {dnav_path.name} ke IPFS lokal...")
    cid = ipfs.upload_file(dnav_path)
    print(f"      IPFS CID         : {cid}")

    print("[2/2] Mencatat metadata & hash integritas ke SQLite Ledger...")
    record_id = ledger.register_record(
        source_filename=header_meta["source_filename"],
        ipfs_cid=cid,
        raw_audio_hash=header_meta["raw_audio_sha256"],
        model_weights_hash=header_meta["model_weights_sha256"],
    )
    print(f"      Record ID        : {record_id}")
    print(f"      Database SQLite  : {VaultPaths.SQLITE_DB_PATH}")


def cmd_list(_args):
    ledger = SQLiteVaultLedger(VaultPaths.SQLITE_DB_PATH, VaultPaths.KEYSTORE_DIR)
    items = ledger.list_active_records()
    if not items:
        print("Belum ada arsip aktif di SQLite Ledger.")
        return
    print(f"{'RECORD ID':<26} | {'FILE ASLI':<24} | {'IPFS CID'}")
    print("-" * 95)
    for it in items:
        print(f"{it['record_id']:<26} | {it['source_filename']:<24} | {it['ipfs_cid']}")


def cmd_stream_ipfs(args):
    """Memverifikasi tanda tangan Ed25519 & hash di SQLite, unduh dari IPFS ke RAM, lalu putar."""
    ledger = SQLiteVaultLedger(VaultPaths.SQLITE_DB_PATH, VaultPaths.KEYSTORE_DIR)
    ipfs = LocalIPFSClient()

    print("[1/3] Memverifikasi tanda tangan Ed25519 & hash di SQLite...")
    rec = ledger.get_and_verify_record(args.record_id)
    if not rec["is_active"] or not rec["ipfs_cid"]:
        raise RuntimeError("Arsip ini sudah dicabut (revoked) di database!")

    print(f"[2/3] Mengunduh CID {rec['ipfs_cid']} dari IPFS langsung ke RAM...")
    dnav_bytes = ipfs.download_bytes(rec["ipfs_cid"])
    salt, header_meta, enc_chunks = parse_dnav_bytes(dnav_bytes)

    if header_meta["raw_audio_sha256"].lower() != rec["raw_audio_hash"].lower():
        raise RuntimeError("PERINGATAN: Hash audio tidak cocok dengan catatan SQLite!")
    if header_meta["model_weights_sha256"].lower() != rec["model_weights_hash"].lower():
        raise RuntimeError("PERINGATAN: Hash bobot model tidak cocok dengan catatan SQLite!")

    print("[3/3] Verifikasi Integritas Lolos! Memulai dekripsi & playback RAM-only...")
    _play_parsed_container(salt, header_meta, enc_chunks)


def cmd_revoke(args):
    """Secure Delete terdesentralisasi: Unpin IPFS + Nonaktifkan di SQLite Ledger."""
    ledger = SQLiteVaultLedger(VaultPaths.SQLITE_DB_PATH, VaultPaths.KEYSTORE_DIR)
    ipfs = LocalIPFSClient()

    old_cid = ledger.revoke_record(args.record_id)
    if old_cid:
        print(f"[1/2] Menghapus pin IPFS CID: {old_cid} & menjalankan GC...")
        ipfs.unpin_and_gc(old_cid)
    print(f"[2/2] Record {args.record_id} dinonaktifkan di SQLite Ledger.")


def cmd_delete(args):
    dnav_path = Path(args.input)
    if not dnav_path.exists():
        dnav_path = VaultPaths.STAGING_DIR / args.input
    if not dnav_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {dnav_path}")

    size = dnav_path.stat().st_size
    with open(dnav_path, "r+b") as f:
        f.write(b"\x00" * size)
        f.flush()
        os.fsync(f.fileno())
    dnav_path.unlink()
    print(f"[Secure Delete] File {dnav_path.name} ditimpa nol dan dihapus permanen.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Decentralized Neural Audio Vault (DNAV) Local CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_enc = subparsers.add_parser("encode", help="Kompresi & enkripsi file audio ke .dnav")
    p_enc.add_argument("input", help="Path file audio (.wav / .flac)")
    p_enc.add_argument("-o", "--output", help="Nama/path file output .dnav", default=None)
    p_enc.set_defaults(func=cmd_encode)

    p_play = subparsers.add_parser("play", help="Dekripsi & putar .dnav lokal lewat RAM-only FIFO")
    p_play.add_argument("input", help="Nama/path file .dnav")
    p_play.set_defaults(func=cmd_play)

    p_pub = subparsers.add_parser("publish", help="Unggah .dnav ke IPFS & catat ke SQLite Ledger")
    p_pub.add_argument("input", help="Nama/path file .dnav")
    p_pub.set_defaults(func=cmd_publish)

    p_list = subparsers.add_parser("list", help="Lihat daftar arsip aktif di SQLite Ledger")
    p_list.set_defaults(func=cmd_list)

    p_stream = subparsers.add_parser("stream-ipfs", help="Verifikasi SQLite & putar langsung dari IPFS")
    p_stream.add_argument("record_id", help="Record ID dari SQLite Ledger")
    p_stream.set_defaults(func=cmd_stream_ipfs)

    p_rev = subparsers.add_parser("revoke", help="Unpin IPFS & nonaktifkan catatan di SQLite")
    p_rev.add_argument("record_id", help="Record ID dari SQLite Ledger")
    p_rev.set_defaults(func=cmd_revoke)

    p_del = subparsers.add_parser("delete", help="Hapus aman (zero-fill wipe) file .dnav lokal")
    p_del.add_argument("input", help="Nama/path file .dnav")
    p_del.set_defaults(func=cmd_delete)

    cli_args = parser.parse_args()
    cli_args.func(cli_args)