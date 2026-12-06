import json
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
import dac
import onnxruntime as ort

from core.quantizer_ac import DeterministicQuantizerAC


class DeterministicNeuralAudioCodec:
    """
    Wrapper deterministik untuk Frozen DAC (44.1 kHz) + Causal RVQ-Transformer (ONNX KV-Cache).
    Mendukung kompatibilitas mundur jika memuat model lama tanpa KV-Cache.
    """

    def __init__(self, models_dir: Path, manifest_path: Path, onnx_provider: str = "CPUExecutionProvider"):
        self.models_dir = Path(models_dir)
        self.manifest_path = Path(manifest_path)

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest model tidak ditemukan: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.sample_rate = int(self.manifest.get("sample_rate", 44100))
        self.chunk_seconds = int(self.manifest.get("chunk_seconds", 5))
        self.num_codebooks = int(self.manifest.get("num_codebooks", 9))
        self.vocab_size = int(self.manifest.get("vocab_size", 1024))
        self.pad_token = int(self.manifest.get("pad_token", 1024))
        self.weights_sha256 = self.manifest["weights_sha256"]
        self.onnx_provider = onnx_provider

        self.quantizer = DeterministicQuantizerAC(vocab_size=self.vocab_size)
        self._sessions: dict[str, ort.InferenceSession] = {}

        # Muat Frozen DAC 44.1 kHz (menggunakan GPU jika PyTorch CUDA tersedia)
        self.dac_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dac_weights_path = dac.utils.download(model_type="44khz")
        self.dac_model = dac.DAC.load(dac_weights_path).to(self.dac_device).eval()

        # Pre-load sesi aktif
        self._get_onnx_session(self.weights_sha256)

    def _get_onnx_session(self, weights_sha256: str) -> ort.InferenceSession:
        if weights_sha256 in self._sessions:
            return self._sessions[weights_sha256]

        onnx_path = self.models_dir / f"transformer_{weights_sha256[:16]}.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Bobot ONNX tidak ditemukan: {onnx_path}")

        actual_hash = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
        if actual_hash != weights_sha256:
            raise RuntimeError(f"Hash bobot ONNX tidak cocok! Diharapkan {weights_sha256}, didapat {actual_hash}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 0  # Otomatis gunakan seluruh core CPU fisik
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = [self.onnx_provider]
        if self.onnx_provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")

        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        self._sessions[weights_sha256] = sess
        return sess

    @staticmethod
    def _is_kv_cache_session(sess: ort.InferenceSession) -> bool:
        input_names = [inp.name for inp in sess.get_inputs()]
        return "past_k_0" in input_names

    def apply_delay_pattern(self, codes: np.ndarray) -> np.ndarray:
        """codes: [K, T] -> delayed: [K, T + K]"""
        K, T = codes.shape
        S = T + K
        delayed = np.full((K, S), self.pad_token, dtype=np.int64)
        for k in range(K):
            delayed[k, k : k + T] = codes[k, :]
        return delayed

    def revert_delay_pattern(self, delayed: np.ndarray) -> np.ndarray:
        """delayed: [K, S] -> codes: [K, S - K]"""
        K, S = delayed.shape
        T = S - K
        codes = np.zeros((K, T), dtype=np.int64)
        for k in range(K):
            codes[k, :] = delayed[k, k : k + T]
        return codes

    def load_and_chunk_audio(self, audio_path: Path, overlap_ms: int = 11) -> tuple[list[np.ndarray], bytes]:
        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        # Konversi ke mono float32 [1, N]
        mono = np.mean(wav, axis=1, keepdims=True).T
        tensor_wav = torch.from_numpy(mono)
        if sr != self.sample_rate:
            tensor_wav = torchaudio.functional.resample(tensor_wav, sr, self.sample_rate)

        raw_pcm_bytes = tensor_wav.numpy().tobytes()
        total_samples = tensor_wav.shape[1]
        chunk_samples = self.chunk_seconds * self.sample_rate
        overlap_samples = int(self.sample_rate * overlap_ms / 1000.0)
        step = max(1, chunk_samples - overlap_samples)

        chunks = []
        for start in range(0, total_samples, step):
            seg = tensor_wav[:, start : start + chunk_samples].numpy()
            if seg.shape[1] < 512:
                break
            chunks.append(seg)
        return chunks, raw_pcm_bytes

    def _run_parallel_forward(self, sess: ort.InferenceSession, inp_tokens: np.ndarray) -> np.ndarray:
        """Menjalankan 1x parallel forward pass untuk seluruh sekuens saat encoding."""
        if not self._is_kv_cache_session(sess):
            return sess.run(["logits"], {"delayed_tokens": inp_tokens})[0]

        # Untuk model KV-Cache, umpankan past_k_i dan past_v_i kosong (past_seq_len = 0)
        n_layers = sum(1 for inp in sess.get_inputs() if inp.name.startswith("past_k_"))
        k_meta = next(inp for inp in sess.get_inputs() if inp.name == "past_k_0")
        n_heads, head_dim = int(k_meta.shape[1]), int(k_meta.shape[3])

        feed = {"delayed_tokens": inp_tokens}
        empty_kv = np.zeros((1, n_heads, 0, head_dim), dtype=np.float32)
        for i in range(n_layers):
            feed[f"past_k_{i}"] = empty_kv
            feed[f"past_v_{i}"] = empty_kv

        return sess.run(["logits"], feed)[0]

    def encode_pcm_chunk(self, pcm_seg: np.ndarray) -> tuple[bytes, int]:
        """pcm_seg: [1, N] float32 -> (compressed_bytes, num_frames)"""
        with torch.no_grad():
            x = torch.from_numpy(pcm_seg).unsqueeze(0).to(self.dac_device)  # [1, 1, N]
            x_pad = self.dac_model.preprocess(x, self.sample_rate)
            _, codes, _, _, _ = self.dac_model.encode(x_pad)
            codes_np = codes.squeeze(0).cpu().numpy().astype(np.int64)  # [9, T]

        num_frames = int(codes_np.shape[1])
        delayed = self.apply_delay_pattern(codes_np)  # [9, S]
        S = delayed.shape[1]

        bos = np.full((1, self.num_codebooks, 1), self.pad_token, dtype=np.int64)
        inp = np.concatenate([bos, delayed[None, :, :-1]], axis=2)  # [1, 9, S]

        sess = self._get_onnx_session(self.weights_sha256)
        logits_all = self._run_parallel_forward(sess, inp)[0]  # [9, S, 1024]

        symbols, prob_tables = [], []
        for t in range(S):
            for k in range(self.num_codebooks):
                sym = int(delayed[k, t])
                if sym == self.pad_token:
                    continue
                prob_tables.append(self.quantizer.logits_to_uint16_probs(logits_all[k, t]))
                symbols.append(sym)

        comp_bytes = self.quantizer.encode_tokens(symbols, prob_tables)
        return comp_bytes, num_frames

    def decode_to_pcm_chunk(self, compressed_bytes: bytes, num_frames: int, weights_sha256: str) -> np.ndarray:
        """Dekoding autoregressive O(S) menggunakan KV-Cache -> Rekonstruksi PCM via Frozen DAC."""
        sess = self._get_onnx_session(weights_sha256)
        S = num_frames + self.num_codebooks
        delayed_rec = np.full((self.num_codebooks, S), self.pad_token, dtype=np.int64)

        decoder = self.quantizer.create_decoder(compressed_bytes)
        cur_token = np.full((1, self.num_codebooks, 1), self.pad_token, dtype=np.int64)

        if self._is_kv_cache_session(sess):
            # Mode Cepat O(S) dengan KV-Cache
            n_layers = sum(1 for inp in sess.get_inputs() if inp.name.startswith("past_k_"))
            k_meta = next(inp for inp in sess.get_inputs() if inp.name == "past_k_0")
            n_heads, head_dim = int(k_meta.shape[1]), int(k_meta.shape[3])

            kv_state = {}
            empty_kv = np.zeros((1, n_heads, 0, head_dim), dtype=np.float32)
            for i in range(n_layers):
                kv_state[f"past_k_{i}"] = empty_kv
                kv_state[f"past_v_{i}"] = empty_kv

            for t in range(S):
                feed = {"delayed_tokens": cur_token, **kv_state}
                outs = sess.run(None, feed)
                logits_step = outs[0][:, :, 0, :]  # [1, 9, 1024]

                # Perbarui KV-Cache untuk langkah t+1
                for i in range(n_layers):
                    kv_state[f"past_k_{i}"] = outs[1 + 2 * i]
                    kv_state[f"past_v_{i}"] = outs[1 + 2 * i + 1]

                next_col = np.full((1, self.num_codebooks, 1), self.pad_token, dtype=np.int64)
                for k in range(self.num_codebooks):
                    if k <= t < k + num_frames:
                        probs_u16 = self.quantizer.logits_to_uint16_probs(logits_step[0, k])
                        sym = self.quantizer.decode_single_symbol(decoder, probs_u16)
                        delayed_rec[k, t] = sym
                        next_col[0, k, 0] = sym
                cur_token = next_col
        else:
            # Fallback mode lama tanpa KV-Cache
            seq_inp = cur_token.copy()
            for t in range(S):
                logits_step = sess.run(["logits"], {"delayed_tokens": seq_inp})[0][:, :, -1, :]
                next_col = np.full((1, self.num_codebooks, 1), self.pad_token, dtype=np.int64)
                for k in range(self.num_codebooks):
                    if k <= t < k + num_frames:
                        probs_u16 = self.quantizer.logits_to_uint16_probs(logits_step[0, k])
                        sym = self.quantizer.decode_single_symbol(decoder, probs_u16)
                        delayed_rec[k, t] = sym
                        next_col[0, k, 0] = sym
                seq_inp = np.concatenate([seq_inp, next_col], axis=2)

        codes_rec = self.revert_delay_pattern(delayed_rec)  # [9, num_frames]
        with torch.no_grad():
            codes_t = torch.from_numpy(codes_rec).unsqueeze(0).to(self.dac_device)  # [1, 9, T]
            z = self.dac_model.quantizer.from_codes(codes_t)[0]
            audio_hat = self.dac_model.decode(z)  # [1, 1, N]
            pcm_out = audio_hat.squeeze().cpu().numpy().astype(np.float32)

        return pcm_out