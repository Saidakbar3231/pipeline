import sys
import os
import numpy as np
import librosa
import soundfile as sf
from audiomentations import Compose, AddBackgroundNoise, TimeStretch, PitchShift, OneOf, Gain, LowPassFilter

os.environ["MUSAN_PATH"] = "./musan"
os.environ["AUG_PROB"] = "1.0"
os.environ["NUM_PROC"] = "1"

SR = 16000

def to_mono_1d(arr) -> np.ndarray:
    if arr is None:
        return np.zeros(SR, dtype=np.float32)
    wav = np.array(arr, dtype=np.float32)
    if wav.ndim == 1:
        return wav
    if wav.ndim == 2:
        if wav.shape[0] == 1: return wav[0]
        if wav.shape[1] == 1: return wav[:, 0]
        if wav.shape[0] == 2: return wav.mean(axis=0)
        if wav.shape[1] == 2: return wav.mean(axis=1)
        return wav.mean(axis=0) if wav.shape[0] < wav.shape[1] else wav.mean(axis=1)
    return wav.flatten()

def get_pipeline():
    print("Creating pipeline...")
    MUSAN_PATH = "./musan"
    print("Checking if MUSAN path exists:", os.path.exists(MUSAN_PATH))
    try:
        pipe = Compose([
            TimeStretch(min_rate=0.9, max_rate=1.1, p=0.4),
            PitchShift(min_semitones=-2, max_semitones=2, p=0.4),
            OneOf([
                AddBackgroundNoise(
                    sounds_path=f"{MUSAN_PATH}/noise/free-sound",
                    min_snr_db=0, max_snr_db=15, p=1.0,
                ),
                AddBackgroundNoise(
                    sounds_path=f"{MUSAN_PATH}/music/fma",
                    min_snr_db=5, max_snr_db=15, p=1.0,
                ),
            ], p=0.9),
            LowPassFilter(min_cutoff_freq=1000, max_cutoff_freq=7500, p=0.2),
            Gain(min_gain_db=-4, max_gain_db=4, p=0.5),
        ])
        print("Pipeline created successfully")
        return pipe
    except Exception as e:
        print("Exception during pipeline creation:", e)
        raise e

try:
    print("Starting debug script")
    # Generate 2 seconds of pure tone (440Hz A note)
    duration = 2.0
    t = np.linspace(0, duration, int(SR * duration), False)
    wav = np.sin(2 * np.pi * 440 * t)
    
    print("Initial wave generated, max amplitude:", np.max(wav))
    
    pipeline = get_pipeline()
    print("Pipeline created")
    
    wav_aug = pipeline(samples=wav, sample_rate=SR)
    print("Pipeline ran. Max amplitude after:", np.max(wav_aug))
    
    # Check if they are different
    if np.array_equal(wav, wav_aug):
        print("FAIL: The output is exactly the same as the input.")
    else:
        print("SUCCESS: The output has been modified by the augmentation pipeline.")
        
    sf.write("debug_output.wav", wav_aug, SR)
    print("Saved to debug_output.wav")
    
except Exception as e:
    import traceback
    traceback.print_exc()
