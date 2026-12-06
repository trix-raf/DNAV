import numpy as np
import constriction


class DeterministicQuantizerAC:
    """
    Mengonversi distribusi logits/probabilitas float32 menjadi tabel integer uint16 (sum=65536)
    secara deterministik, lalu memadatkannya menggunakan Range Coder (constriction).
    """

    TOTAL_FREQ = 65536  # 2^16 presisi tetap

    @staticmethod
    def logits_to_quantized_probs(logits: np.ndarray) -> np.ndarray:
        """
        logits: shape [N, vocab_size] (float32)
        Output: probs float64 terkuantisasi presisi 1/65536 yang 100% identik lintas hardware.
        """
        N, V = logits.shape
        # Stabilitas numerik softmax dalam float64
        logits_64 = logits.astype(np.float64)
        logits_64 -= np.max(logits_64, axis=-1, keepdims=True)
        exp_l = np.exp(logits_64)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        # Setiap simbol mendapat frekuensi minimal 1 agar tidak ada probabilitas 0
        min_freq = 1
        remaining_mass = DeterministicQuantizerAC.TOTAL_FREQ - (V * min_freq)
        if remaining_mass <= 0:
            raise ValueError(f"Vocab size {V} terlalu besar untuk presisi 16-bit.")

        scaled = probs * remaining_mass
        freqs = np.floor(scaled).astype(np.int64) + min_freq
        remainders = scaled - np.floor(scaled)

        # Distribusikan sisa pembulatan ke indeks dengan remainder terbesar secara deterministik
        for i in range(N):
            deficit = DeterministicQuantizerAC.TOTAL_FREQ - int(np.sum(freqs[i]))
            if deficit > 0:
                # Tie-breaking deterministik berdasarkan indeks
                top_indices = np.argsort(-remainders[i], kind="mergesort")[:deficit]
                freqs[i, top_indices] += 1

        # Normalisasi kembali ke float64 eksak (kelipatan 1/65536) untuk constriction
        return freqs.astype(np.float64) / float(DeterministicQuantizerAC.TOTAL_FREQ)

    def encode_tokens(self, tokens: np.ndarray, logits: np.ndarray) -> bytes:
        """
        tokens: 1D array int32 [N]
        logits: 2D array float32 [N, vocab_size]
        """
        quant_probs = self.logits_to_quantized_probs(logits)
        encoder = constriction.stream.queue.RangeEncoder()

        # Buat model konkret untuk setiap simbol tunggal (skalar)
        for sym, prob_dist in zip(tokens.astype(np.int32), quant_probs):
            concrete_model = constriction.stream.model.Categorical(prob_dist, perfect=False)
            encoder.encode(int(sym), concrete_model)

        compressed_words = encoder.get_compressed()
        return compressed_words.tobytes()

    def decode_step(
        self,
        decoder: constriction.stream.queue.RangeDecoder,
        step_logits: np.ndarray,
    ) -> np.ndarray:
        """
        Mendekode 1 langkah waktu secara autoregressive dari logits [B_or_K, vocab_size].
        """
        quant_probs = self.logits_to_quantized_probs(step_logits)
        decoded_syms = np.zeros(len(quant_probs), dtype=np.int64)
        for idx, prob_dist in enumerate(quant_probs):
            concrete_model = constriction.stream.model.Categorical(prob_dist, perfect=False)
            decoded_syms[idx] = decoder.decode(concrete_model)
        return decoded_syms

    @staticmethod
    def create_decoder(compressed_bytes: bytes) -> constriction.stream.queue.RangeDecoder:
        words = np.frombuffer(compressed_bytes, dtype=np.uint32)
        return constriction.stream.queue.RangeDecoder(words)