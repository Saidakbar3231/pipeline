from datasets import load_from_disk
import os
ds = load_from_disk("birlashtirilgan_dataset")
print(ds[0]["audio"])
