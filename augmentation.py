import os
import numpy as np
import librosa
from datasets import load_from_disk, concatenate_datasets
from audiomentations import (
    Compose, AddBackgroundNoise, AddGaussianNoise,
    TimeStretch, PitchShift, OneOf, Gain, LowPassFilter
)

MUSAN_PATH = os.environ.get("MUSAN_PATH", "./musan")
INPUT_DS   = os.environ.get("INPUT_DS", "birlashtirilgan_dataset")
OUTPUT_DS  = os.environ.get("OUTPUT_DS", "birlashtirilgan_dataset_augmented")
SR         = 16000
NUM_PROC   = int(os.environ.get("NUM_PROC", "16"))

# ─────────────────────────────────────────
# 1. MUSAN filter
# ─────────────────────────────────────────

def filter_musan_files(musan_path, min_duration=1.0):
    removed = 0
    for root, _, files in os.walk(musan_path):
        for f in files:
            if not f.endswith(".wav"):
                continue
            path = os.path.join(root, f)
            try:
                duration = librosa.get_duration(path=path)
                if duration < min_duration:
                    os.remove(path)
                    removed += 1
            except Exception:
                os.remove(path)
                removed += 1
    print(f"[INFO] Removed {removed} short/invalid MUSAN files")


# ─────────────────────────────────────────
# 2. Universal audio normalizer
# ─────────────────────────────────────────

def to_mono_1d(arr) -> np.ndarray:
    """
    Har qanday audio array ni 1D float32 mono ga o'tkazadi.
    (samples,)        → o'zgarishsiz
    (1, samples)      → squeeze
    (2, samples)      → stereo mix down
    (samples, 1)      → squeeze
    (samples, 2)      → stereo mix down
    boshqa shape      → flatten
    """
    if arr is None:
        return np.zeros(SR, dtype=np.float32)

    wav = np.array(arr, dtype=np.float32)

    if wav.ndim == 1:
        return wav

    if wav.ndim == 2:
        # (1, samples) yoki (samples, 1)
        if wav.shape[0] == 1:
            return wav[0]
        if wav.shape[1] == 1:
            return wav[:, 0]
        # (2, samples)
        if wav.shape[0] == 2:
            return wav.mean(axis=0)
        # (samples, 2)
        if wav.shape[1] == 2:
            return wav.mean(axis=1)
        # boshqa 2D
        return wav.mean(axis=0) if wav.shape[0] < wav.shape[1] else wav.mean(axis=1)

    # 3D+ → flatten
    return wav.flatten()


# ─────────────────────────────────────────
# 3. Pipeline — multiprocessing safe
# ─────────────────────────────────────────

_PIPELINE = None

def get_pipeline():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    _PIPELINE = Compose([
        TimeStretch(min_rate=0.9, max_rate=1.1, p=0.3),
        PitchShift(min_semitones=-2, max_semitones=2, p=0.2),
        OneOf([
            AddBackgroundNoise(
                sounds_path=f"{MUSAN_PATH}/noise/free-sound",
                min_snr_db=0, max_snr_db=15, p=1.0,
            ),
            AddBackgroundNoise(
                sounds_path=f"{MUSAN_PATH}/noise/sound-bible",
                min_snr_db=5, max_snr_db=18, p=1.0,
            ),
            AddBackgroundNoise(
                sounds_path=f"{MUSAN_PATH}/speech/librivox",
                min_snr_db=13, max_snr_db=20, p=1.0,
            ),
            AddBackgroundNoise(
                sounds_path=f"{MUSAN_PATH}/speech/us-gov",
                min_snr_db=13, max_snr_db=20, p=1.0,
            ),
            AddBackgroundNoise(
                sounds_path=f"{MUSAN_PATH}/music/jamendo",
                min_snr_db=5, max_snr_db=15, p=1.0,
            ),
            AddGaussianNoise(
                min_amplitude=0.001, max_amplitude=0.010, p=1.0,
            ),
        ], p=0.35),
        LowPassFilter(min_cutoff_freq=1000, max_cutoff_freq=7500, p=0.1),
        Gain(min_gain_db=-4, max_gain_db=4, p=0.3),
    ])
    return _PIPELINE


# ─────────────────────────────────────────
# 4. Apply — 50% ehtimol
# ─────────────────────────────────────────

def apply_augment(example):
    # 50% ehtimol
    if np.random.random() > 0.5:
        # original qaytarilsa ham mono 1D ga normalize qilamiz
        wav = to_mono_1d(example["audio"]["array"])
        return {
            "audio": {"array": wav, "sampling_rate": SR},
            "text": example["text"],
            "duration": round(len(wav) / SR, 4),
        }

    wav = to_mono_1d(example["audio"]["array"])

    # Bo'sh tekshiruv
    if len(wav) == 0:
        return example

    duration = example.get("duration") or (len(wav) / SR)
    if duration > 24.5:
        return {
            "audio": {"array": wav, "sampling_rate": SR},
            "text": example["text"],
            "duration": round(len(wav) / SR, 4),
        }

    try:
        wav_aug = get_pipeline()(wav, sample_rate=SR)

        # Augmentdan keyin ham normalize
        wav_aug = to_mono_1d(wav_aug)

        if not np.isfinite(wav_aug).all():
            return {
                "audio": {"array": wav, "sampling_rate": SR},
                "text": example["text"],
                "duration": round(len(wav) / SR, 4),
            }

        wav_aug = np.clip(wav_aug, -1.0, 1.0)

        return {
            "audio": {"array": wav_aug, "sampling_rate": SR},
            "text":  example["text"],
            "duration": round(len(wav_aug) / SR, 4),
        }
    except Exception as e:
        print(f"[WARNING] Augment failed: {e}, using original")
        return {
            "audio": {"array": wav, "sampling_rate": SR},
            "text": example["text"],
            "duration": round(len(wav) / SR, 4),
        }


# ─────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────

def main():
    # MUSAN filter
    print("[INFO] Filtering MUSAN files...")
    filter_musan_files(MUSAN_PATH, min_duration=1.0)

    # Load
    print(f"\n[INFO] Loading: {INPUT_DS}")
    ds = load_from_disk(INPUT_DS)
    total_hours = sum(d for d in ds["duration"] if d is not None) / 3600
    print(f"[INFO] Original: {len(ds):,} samples | ~{total_hours:.0f} soat")

    # Augment
    print(f"\n[INFO] Augmenting (50% per sample)...")
    ds_aug = ds.map(
        apply_augment,
        num_proc=NUM_PROC,
        desc="augmenting",
        keep_in_memory=False,
    )

    # Original + Augmented
    print(f"\n[INFO] Concatenating original + augmented...")
    ds_full = concatenate_datasets([ds, ds_aug])

    # Shuffle
    print("[INFO] Shuffling...")
    ds_full = ds_full.shuffle(seed=42)

    # Stats
    total_final = sum(d for d in ds_full["duration"] if d is not None) / 3600
    print(f"\n{'─'*50}")
    print(f"[INFO] Original  : {len(ds):,} samples | ~{total_hours:.0f} soat")
    print(f"[INFO] Augmented : {len(ds_aug):,} samples")
    print(f"[INFO] Final     : {len(ds_full):,} samples | ~{total_final:.0f} soat")
    print(f"[INFO] Taxminiy disk: ~{total_final * 0.25:.0f} GB")
    print(f"{'─'*50}")

    # Save
    print(f"\n[INFO] Saving to {OUTPUT_DS}...")
    ds_full.save_to_disk(
        OUTPUT_DS,
        num_proc=NUM_PROC,
        max_shard_size="2GB",
    )
    print(f"\n[INFO] Done! → {OUTPUT_DS}")


if __name__ == "__main__":
    main()