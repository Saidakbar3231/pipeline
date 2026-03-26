with open('augmentation.py', 'r') as f:
    content = f.read()

# adding standard lib import 
if "import datasets" not in content:
    content = "import datasets\n" + content
    
# adding fallback to audio processing
content = content.replace(
    'wav = to_mono_1d(example["audio"]["array"])',
    '''try:
        wav = to_mono_1d(example["audio"]["array"])
    except Exception as e:
        import soundfile as sf
        wav, _ = sf.read(example["audio"]["path"])
        wav = to_mono_1d(wav)'''
)

with open('augmentation.py', 'w') as f:
    f.write(content)
