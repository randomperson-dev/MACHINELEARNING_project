import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re
import subprocess
import tempfile
import os
import random
from datetime import datetime


FFMPEG_PATH  = r"C:\ProgramData\chocolatey\lib\ffmpeg\tools\ffmpeg\bin\ffmpeg.exe"
FFPROBE_PATH = r"C:\ProgramData\chocolatey\lib\ffmpeg\tools\ffmpeg\bin\ffprobe.exe"


AUDIO_EXTS = {
    ".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac",
    ".aiff", ".aif", ".wma", ".alac", ".opus"
}

def is_audio(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in AUDIO_EXTS


def _require_ffmpeg() -> None:
    missing = []
    if not Path(FFMPEG_PATH).is_file():
        missing.append(f"ffmpeg: {FFMPEG_PATH}")
    if not Path(FFPROBE_PATH).is_file():
        missing.append(f"ffprobe: {FFPROBE_PATH}")
    if missing:
        raise RuntimeError("Missing executables:\n  " + "\n  ".join(missing))

def _probe_samplerate(path: Path) -> int | None:
    try:
        out = subprocess.check_output(
            [FFPROBE_PATH, "-v", "error",
             "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate",
             "-of", "default=nokey=1:noprint_wrappers=1",
             str(path)],
            stderr=subprocess.STDOUT
        )
        sr_str = out.decode().strip()
        return int(sr_str) if sr_str.isdigit() else None
    except subprocess.CalledProcessError:
        return None

def _probe_channels(path: Path) -> int | None:
    try:
        out = subprocess.check_output(
            [FFPROBE_PATH, "-v", "error",
             "-select_streams", "a:0",
             "-show_entries", "stream=channels",
             "-of", "default=nokey=1:noprint_wrappers=1",
             str(path)],
            stderr=subprocess.STDOUT
        )
        ch_str = out.decode().strip()
        return int(ch_str) if ch_str.isdigit() else None
    except subprocess.CalledProcessError:
        return None

def _ffmpeg_process(in_path: Path, out_path: Path,
                    target_sr: int | None = None,
                    mono: bool = False) -> None:
    """
    Run a single ffmpeg command applying resample/mono
    """
    args = [FFMPEG_PATH, "-y", "-i", str(in_path)]
    if target_sr is not None:
        args += ["-ar", str(target_sr)]
    if mono:
        args += ["-ac", "1"]
    args += [str(out_path)]
    subprocess.check_call(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ---------- processing pipeline ----------
def process_audio_files(files: list[Path],
                        target_sr: int | None = None,
                        mono: bool = False,
                        keep_backups: bool = False) -> dict:
    """
    (resample, mono) to all files.
    """
    _require_ffmpeg()
    stats = {"total": len(files), "converted": 0, "skipped": 0, "failed": 0}

    for p in files:
        try:
            need_change = False

            if target_sr is not None:
                cur_sr = _probe_samplerate(p)
                if cur_sr != target_sr:
                    need_change = True

            # If mono is requested, we’ll process regardless of current channel count
            need_change = need_change or mono

            if not need_change:
                stats["skipped"] += 1
                continue

            # Temp output in same dir (atomic-ish replace)
            with tempfile.NamedTemporaryFile(delete=False, dir=p.parent, suffix=p.suffix) as tmp:
                tmp_path = Path(tmp.name)

            try:
                _ffmpeg_process(
                    p, tmp_path,
                    target_sr=target_sr,
                    mono=mono
                )
                if keep_backups:
                    backup = p.with_suffix(p.suffix + ".bak")
                    if backup.exists():
                        backup.unlink()
                    p.replace(backup)      # original -> .bak
                    tmp_path.replace(p)    # new -> original name
                else:
                    os.replace(tmp_path, p)
                stats["converted"] += 1
            except Exception:
                stats["failed"] += 1
                if tmp_path.exists():
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass

        except Exception:
            stats["failed"] += 1

    return stats

# ---------- auditing & aggregate plots ----------
def gather_audio_stats(file_list: list[Path]) -> pd.DataFrame:
    rows = []
    for p in file_list:
        try:
            sr = _probe_samplerate(p)
            ch = _probe_channels(p)
            rows.append({
                "path": str(p),
                "sample_rate": sr,
                "channels": ch,
            })
        except Exception:
            rows.append({
                "path": str(p),
                "sample_rate": None,
                "channels": None,
            })
    return pd.DataFrame(rows)

def _save_bar(series: pd.Series, title: str, xlabel: str, ylabel: str, out_path: Path):
    ax = series.sort_index().plot(kind="bar", title=title)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def make_aggregate_plots(df_before: pd.DataFrame, df_after: pd.DataFrame, reports_dir: Path, tag: str):
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Sample rate distribution
    _save_bar(df_before["sample_rate"].value_counts(), f"Sample Rate (before) {tag}", "Sample Rate (Hz)", "Count",
              reports_dir / "sample_rate_before.png")
    _save_bar(df_after["sample_rate"].value_counts(), f"Sample Rate (after) {tag}", "Sample Rate (Hz)", "Count",
              reports_dir / "sample_rate_after.png")

    # Channels distribution
    _save_bar(df_before["channels"].value_counts(), f"Channels (before) {tag}", "Channels", "Count",
              reports_dir / "channels_before.png")
    _save_bar(df_after["channels"].value_counts(), f"Channels (after) {tag}", "Channels", "Count",
              reports_dir / "channels_after.png")

def build_audit(df_before: pd.DataFrame, df_after: pd.DataFrame) -> pd.DataFrame:
    merged = df_before.merge(df_after, on="path", suffixes=("_before", "_after"))
    merged["changed_sr"] = merged["sample_rate_before"] != merged["sample_rate_after"]
    merged["changed_channels"] = merged["channels_before"] != merged["channels_after"]
    return merged

# ---------- example visuals (ONLY for a few files) ----------
def _render_waveform_png(in_path: Path, out_png: Path, width=1600, height=400):
    """
     render a waveform image.
    """
    subprocess.check_call([
        FFMPEG_PATH, "-y", "-i", str(in_path),
        "-filter_complex", f"showwavespic=s={width}x{height}",
        "-frames:v", "1", str(out_png)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def _render_spectrogram_png(in_path: Path, out_png: Path, width=1600, height=512):
    """
    render a log-frequency spectrogram.
    """
    subprocess.check_call([
        FFMPEG_PATH, "-y", "-i", str(in_path),
        "-lavfi", f"showspectrumpic=s={width}x{height}:legend=disabled:color=channels:scale=log",
        str(out_png)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def make_example_visuals(files: list[Path], reports_dir: Path, examples: int):

    reports_dir.mkdir(parents=True, exist_ok=True)
    if examples <= 0 or not files:
        return

    pick = files if len(files) <= examples else random.sample(files, examples)
    for idx, p in enumerate(pick, start=1):
        base = f"example_{idx}"
        after = p
        before = p.with_suffix(p.suffix + ".bak")

        # AFTER visuals
        _render_waveform_png(after, reports_dir / f"{base}_after_waveform.png")
        _render_spectrogram_png(after, reports_dir / f"{base}_after_spectrogram.png")

        # BEFORE visuals (only if backups exist)
        if before.exists():
            _render_waveform_png(before, reports_dir / f"{base}_before_waveform.png")
            _render_spectrogram_png(before, reports_dir / f"{base}_before_spectrogram.png")

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Path to dataset root")
    # Processing options (no normalization flags)
    ap.add_argument("--process", action="store_true",
                    help="Process audio (resample/mono) in-place using ffmpeg")
    ap.add_argument("--resample", type=int, default=None,
                    help="Target sample rate (e.g., 16000 or 44100). Omit to keep original")
    ap.add_argument("--mono", action="store_true",
                    help="Convert to mono (1 channel)")
    ap.add_argument("--keep-backups", action="store_true",
                    help="Keep .bak copies of originals when processing")
    # Example visuals
    ap.add_argument("--examples", type=int, default=3,
                    help="Number of example files to visualize (waveform/spectrogram). Use 0 to skip.")
    args = ap.parse_args()

    root = Path(args.root)
    data_dir = root / "data" if (root / "data").is_dir() else root
    if not data_dir.is_dir():
        print(f"Couldn't find a 'data' directory at {root} ")
        return 1

    audio_files = [p for p in data_dir.rglob("*") if is_audio(p)]
    if not audio_files:
        print(f"No audio files found {data_dir}")
        return 1

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("[%Y-%m-%d %H:%M]")

    print("Auditing audio files BEFORE processing")
    try:
        _require_ffmpeg()
    except RuntimeError as e:
        print(f"Processing not possible: {e}")
        return 1

    df_before = gather_audio_stats(audio_files)
    (reports / "audio_stats_before.csv").write_text(df_before.to_csv(index=False), encoding="utf-8")
    print(f"Saved: {reports/'audio_stats_before.csv'}")

    # ---- Optional processing
    if args.process:
        stats = process_audio_files(
            audio_files,
            target_sr=args.resample,
            mono=args.mono,
            keep_backups=args.keep_backups
        )
        print(f"Process summary: converted={stats['converted']}, "
              f"skipped={stats['skipped']}, failed={stats['failed']}, total={stats['total']}")

    print("Auditing audio files AFTER processing")
    df_after = gather_audio_stats(audio_files)
    (reports / "audio_stats_after.csv").write_text(df_after.to_csv(index=False), encoding="utf-8")
    print(f"Saved: {reports/'audio_stats_after.csv'}")

    make_aggregate_plots(df_before, df_after, reports, tag)

    audit = build_audit(df_before, df_after)
    (reports / "processing_audit.csv").write_text(audit.to_csv(index=False), encoding="utf-8")
    print(f"Saved: {reports/'processing_audit.csv'}")

    make_example_visuals(audio_files, reports, args.examples)
    classes = []
    folds = []
    fold_re = re.compile(r"^fold\d+$", re.IGNORECASE)

    for p in audio_files:
        try:
            rel = p.relative_to(data_dir)
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) < 2:
            classes.append("_unknown")
        else:
            classes.append(parts[0])

        fold = next((part for part in parts if fold_re.match(part)), None)
        if fold:
            folds.append(fold)

    total = len(audio_files)
    class_counts = pd.Series(Counter(classes)).sort_index()
    print(f"Total clips: {total}\n")
    print("Per-class counts:")
    print(class_counts.to_string())

    class_counts.plot(kind="bar", title="Clips per class")
    plt.xlabel("Class"); plt.ylabel("Count"); plt.tight_layout()
    plt.savefig(reports / "class_distribution.png", dpi=150); plt.close()

    print(f"\nSaved plots to: {reports}")
    return 0

if __name__ == "__main__":
    main()
