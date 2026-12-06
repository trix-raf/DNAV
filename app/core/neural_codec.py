import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort
import dac
from audiotools import AudioSignal

from core.quantizer_ac import DeterministicQuantizerAC


class DeterministicNeuralAudioCodec:
    """
    Mengelola siklus AI kompresi & dekompresi token RVQ:
    - Encode : Audio PCM -> Frozen DAC -> Delay Pattern -> ONNX Parallel Forward -> uint16 RangeEncoder
    - Decode : uint16 RangeDecoder -> ONNX Autoregressive (Step-by-Step) -> Revert Delay -> Frozen DAC -> PCM
    """

    def __init__(self, models_dir: Path, manifest_path: Path, onnx_provider: str = "CPUExecutionProvider"):
        self.models_dir = Path(models_dir)
        self.manifest_path = Path(manifest_path)

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest tidak ditemukan di {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.sample_rate: int = self.manifest["sample_rate"]
        self.chunk_seconds: int = self.manifest["chunk_seconds"]
        self.num_codebooks: int = self.manifest["num_codebooks"]
        self.vocab_size: int = self.manifest["vocab_size"]
        self.pad_token: int = self.manifest["pad_token"]
        self.weights_sha256: str = self.manifest["weights_sha256"]

        self.quantizer = DeterministicQuantizerAC()
        self._ort_sessions: dict[str, ort.InferenceSession] = {}
        self.onnx_provider = onnx_provider

        # Muat Frozen DAC 44.1kHz (untuk konversi gelombang <-> token RVQ)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dac_weights = dac.utils.download(model_type="44khz")
        self.dac_model = dac.DAC.load(dac_weights).to(self.device)
        self.dac_model.eval()
        for p in self.dac_model.parameters():
            p.requires_grad = False

    def _get_ort_session(self, weights_sha256: str | None = None) -> ort.InferenceSession:
        target_hash = weights_sha256 or self.weights_sha256
        if target_hash in self._ort_sessions:
            return self._ort_sessions[target_hash]

        onnx_path = self.models_dir / f"transformer_{target_hash[:16]}.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"File model ONNX tidak ditemukan: {onnx_path}")

        # Konfigurasi deterministik ONNX Runtime
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 0  # Otomatis memakai seluruh core fisik CPU
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=[self.onnx_provider],
        )
        self._ort_sessions[target_hash] = session
        return session

    def apply_delay_pattern(self, codes: np.ndarray) -> np.ndarray:
        """
        codes: [K, T] dengan nilai 0..1023
        Output: [K, T + K] dengan padding PAD_TOKEN
        """
        K, T = codes.shape
        delayed = np.full((K, T + K), self.pad_token, dtype=np.int64)
        for k in range(K):
            delayed[k, k : k + T] = codes[k, :]
        return delayed

    def revert_delay_pattern(self, delayed: np.ndarray) -> np.ndarray:
        """Mengembalikan [K, T + K] menjadi [K, T]."""
        K, T_plus_K = delayed.shape
        T = T_plus_K - K
        reverted = np.zeros((K, T), dtype=np.int64)
        for k in range(K):
            reverted[k, :] = delayed[k, k : k + T]
        return reverted

    def load_and_chunk_audio(self, audio_path: Path, overlap_ms: int = 11) -> tuple[list[np.ndarray], bytes]:
        """
        Membaca audio, menormalisasi ke 44.1 kHz mono, menghitung SHA-256 raw PCM,
        dan memotongnya menjadi segmen 5 detik (+ overlap singkat untuk crossfade halus).
        """
        wav, sr = sf.read(audio_path, dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)

        if sr != self.sample_rate:
            sig = AudioSignal(wav[None, None, :], sample_rate=sr).resample(self.sample_rate)
            wav = sig.audio_data.squeeze().numpy().astype(np.float32)

        raw_pcm_bytes = wav.tobytes()
        chunk_samples = self.sample_rate * self.chunk_seconds
        overlap_samples = int(round(self.sample_rate * (overlap_ms / 1000.0)))

        chunks: list[np.ndarray] = []
        total_len = len(wav)
        pos = 0
        while pos < total_len:
            end = min(pos + chunk_samples + overlap_samples, total_len)
            seg = wav[pos:end]
            if len(seg) > 0:
                chunks.append(seg)
            if end >= total_len:
                break
            pos += chunk_samples

        return chunks, raw_pcm_bytes

    def encode_pcm_chunk(self, pcm_segment: np.ndarray) -> tuple[bytes, int]:
        """
        Mengonversi 1 segmen PCM float32 menjadi payload terkompresi (bytes) + jumlah frame asli T.
        """
        with torch.no_grad():
            x = torch.from_numpy(pcm_segment).float().unsqueeze(0).unsqueeze(0).to(self.device)
            x_prep = self.dac_model.preprocess(x, self.sample_rate)
            _, codes, _, _, _ = self.dac_model.encode(x_prep)
            codes_np = codes.squeeze(0).cpu().numpy().astype(np.int64)  # [9, T]

        _, T = codes_np.shape
        delayed_gt = self.apply_delay_pattern(codes_np)  # [9, S] dimana S = T + 9
        S = delayed_gt.shape[1]

        # Input kausal: geser kanan 1 langkah dengan awalan PAD_TOKEN
        bos = np.full((self.num_codebooks, 1), self.pad_token, dtype=np.int64)
        inp = np.concatenate([bos, delayed_gt[:, :-1]], axis=1)[None, :, :]  # [1, 9, S]

        session = self._get_ort_session()
        # logits_all: [1, 9, S, 1024] -> squeeze batch -> [9, S, 1024]
        logits_all = session.run(["logits"], {"delayed_tokens": inp})[0][0]

        # Kumpulkan simbol aktif (non-PAD) dan logits-nya sesuai urutan waktu t, lalu codebook k
        active_symbols: list[int] = []
        active_logits: list[np.ndarray] = []
        for t in range(S):
            for k in range(self.num_codebooks):
                sym = int(delayed_gt[k, t])
                if sym == self.pad_token:
                    continue
                active_symbols.append(sym)
                active_logits.append(logits_all[k, t])

        compressed_bytes = self.quantizer.encode_tokens(
            np.array(active_symbols, dtype=np.int32),
            np.stack(active_logits, axis=0),
        )
        return compressed_bytes, T

    def decode_to_pcm_chunk(
        self,
        compressed_bytes: bytes,
        num_frames: int,
        weights_sha256: str | None = None,
    ) -> np.ndarray:
        """
        Mendekode bitstream terkompresi kembali ke token RVQ secara autoregressive,
        lalu merekonstruksi gelombang PCM float32 via Frozen DAC Decoder.
        """
        K = self.num_codebooks
        T = num_frames
        S = T + K

        session = self._get_ort_session(weights_sha256)
        decoder = self.quantizer.create_decoder(compressed_bytes)

        # Buffer sekuens kausal dimulai dari BOS (PAD_TOKEN)
        causal_seq = np.full((1, K, 1), self.pad_token, dtype=np.int64)
        reconstructed_delayed = np.full((K, S), self.pad_token, dtype=np.int64)

        for t in range(S):
            # Jalankan forward pass ONNX hingga langkah t
            logits_seq = session.run(["logits"], {"delayed_tokens": causal_seq})[0][0]  # [K, t+1, 1024]
            step_logits = logits_seq[:, -1, :]  # [K, 1024]

            # Cek codebook mana yang aktif pada posisi t (bukan PAD_TOKEN pada delay pattern)
            active_ks = [k for k in range(K) if k <= t < k + T]
            if active_ks:
                decoded_syms = self.quantizer.decode_step(decoder, step_logits[active_ks])
                for idx, k in enumerate(active_ks):
                    reconstructed_delayed[k, t] = int(decoded_syms[idx])

            # Tambahkan kolom token baru ke input kausal untuk langkah berikutnya
            if t < S - 1:
                next_col = reconstructed_delayed[:, t].reshape(1, K, 1)
                causal_seq = np.concatenate([causal_seq, next_col], axis=2)

        codes_np = self.revert_delay_pattern(reconstructed_delayed)  # [9, T]

        with torch.no_grad():
            codes_tensor = torch.from_numpy(codes_np).long().unsqueeze(0).to(self.device)
            z = self.dac_model.quantizer.from_codes(codes_tensor)[0]
            pcm_out = self.dac_model.decode(z).squeeze().cpu().numpy().astype(np.float32)

        return pcm_out