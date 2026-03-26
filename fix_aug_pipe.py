import sys
import logging
from audiomentations import Compose, AddBackgroundNoise
try:
    AddBackgroundNoise(sounds_path='./musan/noise/free-sound')
except Exception as e:
    print(f"Error loading background noise: {e}")
