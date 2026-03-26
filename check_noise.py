import os
import io
import soundfile as sf
import numpy as np
from datasets import load_from_disk
import librosa

try:
    print("Checking dataset...")
    ds_orig = load_from_disk("birlashtirilgan_dataset_test_in")
    ds_aug = load_from_disk("birlashtirilgan_dataset_test_out")
    
    print(f"Orig size: {len(ds_orig)}, Aug size: {len(ds_aug)}")
    
    if len(ds_orig) > 0 and len(ds_aug) > 0:
        item_orig = ds_orig[0]
        item_aug = ds_aug[0]
        
        print(f"Orig keys: {item_orig.keys()}")
        print(f"Aug keys: {item_aug.keys()}")
        
        if 'bytes' in item_orig['audio'] and item_orig['audio']['bytes'] is not None:
            wav_orig, _ = sf.read(io.BytesIO(item_orig['audio']['bytes']))
        else:
            wav_orig, _ = librosa.load(item_orig['audio']['path'], sr=16000)
            
        if 'bytes' in item_aug['audio'] and item_aug['audio']['bytes'] is not None:
            wav_aug, _ = sf.read(io.BytesIO(item_aug['audio']['bytes']))
            print(f"Aug bytes len: {len(item_aug['audio']['bytes'])}")
        else:
            print("NO BYTES IN AUGMENTED DATASET!")
            
        print(f"Orig max: {np.max(wav_orig):.4f}, min: {np.min(wav_orig):.4f}, std: {np.std(wav_orig):.4f}")
        print(f"Aug max: {np.max(wav_aug):.4f}, min: {np.min(wav_aug):.4f}, std: {np.std(wav_aug):.4f}")
        
        if np.array_equal(wav_orig, wav_aug):
            print("ARRAYS ARE EXACTLY EQUAL. AUGMENTATION SILENTLY FAILED.")
        else:
            print("ARRAYS ARE DIFFERENT. NOISE WAS ADDED IN THE DATASET.")
except Exception as e:
    print(f"Error: {e}")
