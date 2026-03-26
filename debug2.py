import os
from stt_v2 import process_segment_v2
from audio_utils import get_duration

segments_dir = "segments"
files = sorted(os.listdir(segments_dir))[:3]

filters = {}  # config.py dagi default qiymatlar

for fname in files:
    fpath = os.path.join(segments_dir, fname)
    seg = {
        "file": fpath,
        "file_name": fname,
        "source": "youtube",
        "source_url": "",
        "duration": get_duration(fpath),
    }
    res = process_segment_v2(seg, filters)
    print(f"{fname}")
    print(f"  duration={seg['duration']:.1f}s")
    print(f"  status={res['status']}  reason={res.get('reason','')}")
    print(f"  transcription={res.get('transcription','')[:60]}")
    print()
