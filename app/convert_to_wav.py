import argparse
import subprocess
from pathlib import Path
import imageio_ffmpeg
from tqdm import tqdm

# Daftar ekstensi audio yang didukung untuk dikonversi
SUPPORTED_EXTS = {".mp3", ".aac", ".m4a", ".ogg", ".opus", ".flac", ".wma", ".webm", ".mp4"}


def convert_single_file(
    ffmpeg_exe: str,
    input_path: Path,
    output_path: Path,
    sample_rate: int = 44100,
    mono: bool = True,
) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    channels = "1" if mono else "2"

    cmd = [
        ffmpeg_exe,
        "-y",                  # Timpa jika file output sudah ada
        "-i", str(input_path), # File sumber
        "-vn",                 # Abaikan stream video (jika input .mp4/.webm)
        "-acodec", "pcm_s16le",# Format WAV standar 16-bit PCM
        "-ar", str(sample_rate),
        "-ac", channels,
        str(output_path),
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Batch Audio Converter ke WAV 44.1kHz untuk DNAV")
    parser.add_argument("input", help="Path ke 1 file audio ATAU folder berisi banyak file audio")
    parser.add_argument("-o", "--output", default=None, help="Folder output (default: <input>_wav)")
    parser.add_argument("--sr", type=int, default=44100, help="Target sample rate (default: 44100 Hz)")
    parser.add_argument("--stereo", action="store_true", help="Simpan sebagai stereo (default: mono sesuai DAC)")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Path tidak ditemukan: {input_path}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    is_mono = not args.stereo

    # Mode 1: Input berupa satu file
    if input_path.is_file():
        out_dir = Path(args.output).resolve() if args.output else input_path.parent
        out_file = out_dir / f"{input_path.stem}.wav"
        print(f"Mengonversi: {input_path.name} -> {out_file}")
        ok = convert_single_file(ffmpeg_exe, input_path, out_file, args.sr, is_mono)
        if ok:
            print("Berhasil!")
        else:
            print("Gagal mengonversi file.")
        return

    # Mode 2: Input berupa folder (scan rekursif semua subfolder)
    out_dir = Path(args.output).resolve() if args.output else input_path.parent / f"{input_path.name}_wav"
    files = [
        p for p in sorted(input_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]

    if not files:
        print(f"Tidak ditemukan file audio ({', '.join(SUPPORTED_EXTS)}) di {input_path}")
        return

    print(f"Ditemukan {len(files)} file audio. Mengonversi ke WAV ({args.sr} Hz, {'Mono' if is_mono else 'Stereo'})...")
    success = 0
    for f in tqdm(files, desc="Converting"):
        rel_path = f.relative_to(input_path)
        target_wav = (out_dir / rel_path).with_suffix(".wav")
        if convert_single_file(ffmpeg_exe, f, target_wav, args.sr, is_mono):
            success += 1
        else:
            print(f"\n[Gagal] {f.name}")

    print(f"\nSelesai! {success}/{len(files)} file tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()