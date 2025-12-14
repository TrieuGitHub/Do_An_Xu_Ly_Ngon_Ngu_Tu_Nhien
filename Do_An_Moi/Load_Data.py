# ====================== BƯỚC 2: LOAD DATA TỪ FILE ĐÃ GIẢI NÉN ======================
import os
from torch.utils.data import Dataset, DataLoader
from torchtext.data.utils import get_tokenizer

# Thay đường dẫn này thành thư mục chứa 6 file của bạn
DATA_PATH = "data"          # hoặc "E:/.../Multi30K" tùy bạn để đâu

def read_file(filepath):
    with open(filepath, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

# Đọc dữ liệu
train_en = read_file(os.path.join(DATA_PATH, "train.en"))
train_fr = read_file(os.path.join(DATA_PATH, "train.fr"))
val_en   = read_file(os.path.join(DATA_PATH, "val.en"))
val_fr   = read_file(os.path.join(DATA_PATH, "val.fr"))
test_en  = read_file(os.path.join(DATA_PATH, "test.en"))
test_fr  = read_file(os.path.join(DATA_PATH, "test.fr"))

print(f"Train   : {len(train_en):,} cặp")
print(f"Valid   : {len(val_en):,} cặp")
print(f"Test    : {len(test_en):,} cặp")

# In thử 2 mẫu
for i in range(2):
    print(f"\nEN: {train_en[i]}")
    print(f"FR: {train_fr[i]}")