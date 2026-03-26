from datasets import Dataset, Audio
ds = Dataset.from_dict({"audio": ["./app.py"]})
ds = ds.cast_column("audio", Audio(decode=False))
print(ds[0])
