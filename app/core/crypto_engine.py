import os
import hashlib
from dataclasses import dataclass
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305


@dataclass
class EncryptedChunk:
    chunk_index: int
    nonce: bytes          # 12 bytes
    ciphertext: bytes     # Termasuk 16-byte Poly1305 authentication tag
    num_frames: int       # Panjang frame aktual (untuk chunk terakhir < 5 detik)


class VaultCryptoEngine:
    """
    Zero-Knowledge Client-Side Cryptography:
    - KDF  : Argon2id (64 MB memory cost, 3 iterations, 4 lanes)
    - AEAD : ChaCha20-Poly1305 (256-bit key, 96-bit unique nonce per chunk)
    """

    SALT_SIZE = 16
    NONCE_SIZE = 12
    KEY_SIZE = 32

    @staticmethod
    def derive_key_from_password(password: str, salt: bytes | None = None) -> tuple[bytearray, bytes]:
        if salt is None:
            salt = os.urandom(VaultCryptoEngine.SALT_SIZE)

        kdf = Argon2id(
            salt=salt,
            length=VaultCryptoEngine.KEY_SIZE,
            iterations=3,
            lanes=4,
            memory_cost=65536,  # 64 MiB
        )
        raw_key = kdf.derive(password.encode("utf-8"))
        # Simpan sebagai mutable bytearray agar bisa di-zero-fill saat sesi ditutup
        return bytearray(raw_key), salt

    @staticmethod
    def generate_file_key() -> bytearray:
        """Membuat kunci simetris unik 256-bit khusus per file audio."""
        return bytearray(os.urandom(VaultCryptoEngine.KEY_SIZE))

    @staticmethod
    def shred_key(key_buffer: bytearray) -> None:
        """Menimpa buffer kunci di RAM dengan nol (Cryptographic Erasure)."""
        if isinstance(key_buffer, bytearray):
            for i in range(len(key_buffer)):
                key_buffer[i] = 0

    @staticmethod
    def sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def sha256_file(file_path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()

    @staticmethod
    def encrypt_chunk(
        key: bytearray,
        chunk_index: int,
        compressed_payload: bytes,
        num_frames: int,
        associated_data: bytes = b"",
    ) -> EncryptedChunk:
        nonce = os.urandom(VaultCryptoEngine.NONCE_SIZE)
        cipher = ChaCha20Poly1305(bytes(key))
        # Ikut mengautentikasi nomor urut chunk & jumlah frame agar anti-tampering
        aad = associated_data + chunk_index.to_bytes(4, "little") + num_frames.to_bytes(4, "little")
        ciphertext = cipher.encrypt(nonce, compressed_payload, aad)
        return EncryptedChunk(
            chunk_index=chunk_index,
            nonce=nonce,
            ciphertext=ciphertext,
            num_frames=num_frames,
        )

    @staticmethod
    def decrypt_chunk(
        key: bytearray,
        enc_chunk: EncryptedChunk,
        associated_data: bytes = b"",
    ) -> bytes:
        cipher = ChaCha20Poly1305(bytes(key))
        aad = (
            associated_data
            + enc_chunk.chunk_index.to_bytes(4, "little")
            + enc_chunk.num_frames.to_bytes(4, "little")
        )
        # Otomatis memverifikasi tag Poly1305; melempar InvalidTag jika 1 bit saja rusak/dimodifikasi
        return cipher.decrypt(enc_chunk.nonce, enc_chunk.ciphertext, aad)