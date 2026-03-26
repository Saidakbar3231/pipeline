import os
from filter_audio import filter_audio
from audio_utils import get_duration

segments_dir = "segments"
files = sorted(f for f in os.listdir(segments_dir) if f.startswith("ruoc9wcyOHE"))

print(f"Jami: {len(files)} ta segment\n")

for fname in files[:5]:
    fpath = os.path.join(segments_dir, fname)
    seg = {
        "file": fpath,
        "file_name": fname,
        "duration": get_duration(fpath),
    }
    ok, reason = filter_audio(
        seg,
        snr_min=0.0,
        duration_min=3.0,
        duration_max=30.0,
        silence_max=70.0,
    )
    print(f"{fname}")
    print(f"  duration={seg['duration']:.1f}s  snr={seg.get('snr_score')}  silence={seg.get('silence_ratio')}")
    print(f"  → {'OK' if ok else 'FILTERED: ' + reason}")
    print()
