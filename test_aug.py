from datasets import load_from_disk
import soundfile as sf
import numpy as np

try:
    ds = load_from_disk('birlashtirilgan_dataset_augmented')
    item = ds[1]
    print(type(item['audio']))
    if isinstance(item['audio'], dict):
        print(item['audio'].keys())
        if 'array' in item['audio']:
            print(type(item['audio']['array']))
            if isinstance(item['audio']['array'], list):
                print("Len of array:", len(item['audio']['array']))
except Exception as e:
    print("Error:", e)
