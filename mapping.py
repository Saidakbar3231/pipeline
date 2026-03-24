import os
from typing import Optional
from dataclasses import dataclass

import torch
from datasets import load_dataset, load_from_disk, concatenate_datasets, Audio, Features, Value, Dataset
from transformers import (
    WhisperFeatureExtractor,
    WhisperProcessor,
    WhisperTokenizer
)


@dataclass
class Config:
    # Model
    model_name: str = os.environ.get("MODEL_NAME", "openai/whisper-large-v3")
    language: str = "Uzbek"
    task: str = "transcribe"

    # Dataset
    output_dir: str = os.environ.get("OUTPUT_DIR", "full_mapping_dataset_v2")
    hf_token: str = os.environ.get("HF_TOKEN", "")

    # Audio
    sampling_rate: int = 16000
    min_audio_duration: float = 1.0


DS_NAMES = [d.strip() for d in os.environ.get("DS_NAMES", "").split(",") if d.strip()]
NUM_PROC = int(os.environ.get("NUM_PROC", "20"))


class WhisperDatasetPreprocessor:
    def __init__(self, config: Config):
        self.config = config
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(config.model_name)
        self.tokenizer = WhisperTokenizer.from_pretrained(
            config.model_name,
            language=config.language,
            task=config.task
        )
        self.processor = WhisperProcessor.from_pretrained(
            config.model_name,
            language=config.language,
            task=config.task
        )

    def prepare_features(self, batch: dict) -> dict:
        audio = batch["audio"]
        batch["input_features"] = self.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = self.tokenizer(batch["text"]).input_ids
        return batch


def load_and_concat(config: Config) -> Dataset:
    target_features = Features({
        "audio": Audio(sampling_rate=config.sampling_rate),
        "text": Value("string"),
    })

    all_ds = []
    for name in DS_NAMES:
        print(f"Yuklanmoqda: {name}")
        if os.path.exists(name):
            ds = load_from_disk(name)
        else:
            ds = load_dataset(name, token=config.hf_token, split="train")
            
        if "transcription" in ds.column_names:
            ds = ds.rename_column("transcription", "text")
            
        ds = ds.cast(target_features)
        all_ds.append(ds)

    print("Datasetlar birlashtirilmoqda...")
    return concatenate_datasets(all_ds)


def main():
    config = Config()

    # 1. Load & concat
    dataset = load_and_concat(config)
    print(dataset)
    print(dataset[0])
    print("#" * 50)

    # 2. Preprocessor
    print("Preprocessor yaratilmoqda...")
    preprocessor = WhisperDatasetPreprocessor(config)

    # 3. Map features
    print("Dataset tayyorlanmoqda...")
    dataset = dataset.map(
        preprocessor.prepare_features,
        num_proc=NUM_PROC
    )

    # 4. Save
    print(f"Dataset saqlanmoqda: {config.output_dir}")
    dataset.save_to_disk(config.output_dir)
    print("✅ Tayyor!")


if __name__ == "__main__":
    main()
