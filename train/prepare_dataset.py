import os
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
RAW_SPEECH_DIR = BASE_DIR / "dataset" / "raw_speech"
RAW_SPEECH_DIR.mkdir(parents=True, exist_ok=True)


def generate_dummy_speech(num_files: int = 50, sr: int = 44100):
    """Membuat klip audio sintetis mirip formant suara manusia untuk uji cepat pipeline."""
    print(f"Membuat {num_files} file audio uji coba di {RAW_SPEECH_DIR}...")
    rng = np.random.default_rng(42)
    for i in tqdm(range(num_files)):
        duration = rng.uniform(5.2, 7.5)  # Minimal > 5 detik untuk 1 chunk
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        
        # Simulasi frekuensi fundamental suara manusia (110Hz - 220Hz) + harmonik formant
        f0 = rng.uniform(110.0, 220.0)
        envelope = 0.5 * (1.0 + np.sin(2 * np.pi * rng.uniform(2.0, 4.5) * t))  # Ritme suku kata
        signal = (
            0.5 * np.sin(2 * np.pi * f0 * t)
            + 0.3 * np.sin(2 * np.pi * (f0 * 2.5) * t)
            + 0.15 * np.sin(2 * np.pi * (f0 * 4.2) * t)
        ) * envelope
        
        # Normalisasi ringan
        signal = (signal / (np.max(np.abs(signal)) + 1e-8) * 0.8).astype(np.float32)
        out_path = RAW_SPEECH_DIR / f"sample_speech_{i:04d}.wav"
        sf.write(out_path, signal, sr)
    print("Selesai! Dataset uji coba siap digunakan.")


def download_librispeech_subset(max_samples: int = 2000):
    """Mengunduh subset LibriSpeech Clean (44.1kHz resampled) via HuggingFace datasets."""
    from datasets import load_dataset, Audio
    print(f"Mengunduh hingga {max_samples} klip LibriSpeech clean ke {RAW_SPEECH_DIR}...")
    
    # Streaming agar tidak memakan ruang disk cache berlebih
    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=44100))
    
    saved = 0
    for item in tqdm(ds, total=max_samples):
        audio_arr = np.array(item["audio"]["array"], dtype=np.float32)
        # Ambil hanya klip dengan durasi >= 5.0 detik agar pas 1 chunk penuh
        if len(audio_arr) >= 44100 * 5:
            out_path = RAW_SPEECH_DIR / f"libri_{saved:05d}.wav"
            sf.write(out_path, audio_arr, 44100)
            saved += 1
        if saved >= max_samples:
            break
    print(f"Berhasil menyimpan {saved} file audio 44.1kHz ke {RAW_SPEECH_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Siapkan dataset speech untuk DNAV")
    parser.add_argument("--mode", choices=["dummy", "librispeech"], default="dummy",
                        help="Gunakan 'dummy' untuk tes cepat, 'librispeech' untuk training nyata")
    parser.add_argument("--max_samples", type=int, default=2000,
                        help="Jumlah maksimal klip jika menggunakan mode librispeech")
    args = parser.parse_args()

    if args.mode == "dummy":
        generate_dummy_speech(num_files=50)
    else:
        download_librispeech_subset(max_samples=args.max_samples)