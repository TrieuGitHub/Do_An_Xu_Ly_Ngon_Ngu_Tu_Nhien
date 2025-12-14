# === KIỂM TRA PHIÊN BẢN ĐẦY ĐỦ – CHẠY 1 LẦN TRƯỚC KHI NỘP ===
import sys
import torch
import torchtext
import torchvision
import torchaudio
import spacy
import sacrebleu
import numpy
import matplotlib
import pandas
import tqdm
import nltk

print("═" * 60)
print("PHIÊN BẢN CÁC THƯ VIỆN – ĐỒ ÁN DỊCH MÁY ENCODER-DECODER LSTM")
print("═" * 60)
print(f"{'Python':<20}: {sys.version.split()[0]}")
print(f"{'PyTorch':<20}: {torch.__version__}") 
print(f"{'TorchVision':<20}: {torchvision.__version__}")
print(f"{'TorchAudio':<20}: {torchaudio.__version__}")
print(f"{'TorchText':<20}: {torchtext.__version__}")
print(f"{'Spacy':<20}: {spacy.__version__}")
print(f"{'SacreBLEU':<20}: {sacrebleu.__version__}")
print(f"{'NumPy':<20}: {numpy.__version__}")
print(f"{'Matplotlib':<20}: {matplotlib.__version__}")
print(f"{'Pandas':<20}: {pandas.__version__}")
print(f"{'tqdm':<20}: {tqdm.__version__}")
print(f"{'NLTK':<20}: {nltk.__version__}")
print(f"{'CUDA available':<20}: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"{'CUDA version':<20}: {torch.version.cuda}")
    print(f"{'GPU':<20}: {torch.cuda.get_device_name(0)}")
print("═" * 60)

# Kiểm tra luôn model spacy có tải chưa
try:
    spacy.load("en_core_web_sm")
    spacy.load("fr_core_news_sm")
    print("Spacy models (en + fr): ĐÃ TẢI THÀNH CÔNG")
except:
    print("Spacy models: CHƯA TẢI (chạy python -m spacy download en_core_web_sm và fr_core_news_sm)")
