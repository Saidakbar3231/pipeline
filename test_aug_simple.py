import os
import io
import soundfile as sf
from datasets import load_from_disk
import numpy as np

try:
    ds = load_from_disk('birlashtirilgan_dataset_augmented')
    print("Dataset size:", len(ds))
    if len(ds) == 0:
        print("Dataset is empty")
        exit()

    item = ds[0]
    audio_dict = item.get("audio")
    
    if not isinstance(audio_dict, dict):
        print("audio is not a dict:", type(audio_dict))
        exit()

    if "bytes" not in audio_dict:
        print("No 'bytes' found in audio dict. Keys:", audio_dict.keys())
        exit()

    wav_bytes = audio_dict["bytes"]
    print("Bytes length:", len(wav_bytes))

    wav, sr = sf.read(io.BytesIO(wav_bytes))
    print("Max amplitude of WAV bytes:", np.max(wav))
    print("Std of WAV bytes:", np.std(wav))

except Exception as e:
    print("Error:", e)
