import librosa
import soundfile as sf
import numpy as np
from audiomentations import Compose, AddBackgroundNoise, TimeStretch, PitchShift, OneOf, Gain, LowPassFilter
import sys
import os

print("Testing Audiomentations directly")
MUSAN_PATH = "./musan"
SR = 16000

pipeline = Compose([
    AddBackgroundNoise(
        sounds_path=f"{MUSAN_PATH}/noise/free-sound",
        min_snr_db=0, max_snr_db=5, p=1.0,
    )
])

# Find an actual file
test_file = None
for root, _, files in os.walk('outputs'):
    for f in files:
        if f.endswith('.wav'):
            test_file = os.path.join(root, f)
            break
    if test_file:
        break

if not test_file:
    print("Test file not found!")
    sys.exit(1)

print("Testing on", test_file)

wav, sr = librosa.load(test_file, sr=SR)
print("Original max:", np.max(wav), "min:", np.min(wav))

try:
    wav_aug = pipeline(samples=wav, sample_rate=SR)
    print("Augmented max:", np.max(wav_aug), "min:", np.min(wav_aug))
    
    if np.array_equal(wav, wav_aug):
        print("ARRAYS ARE EXACTLY EQUAL. AUGMENTATION DID NOT WORK.")
    else:
        print("ARRAYS ARE DIFFERENT. AUGMENTATION WORKED IN PYTHON.")
        
    sf.write("debug_original.wav", wav, SR)
    sf.write("debug_augmented.wav", wav_aug, SR)
    print("Saved debug_original.wav and debug_augmented.wav")
except Exception as e:
    print("Error during augmentation:", e)
