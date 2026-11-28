"""
Turn a text file into numbers the model can train on (character-level tokenizer).

    python data/prepare_char.py shakespeare_char       # reads data/shakespeare_char/input.txt
    python data/prepare_char.py my_text                # reads data/my_text/input.txt

Every unique character becomes one "token". Writes into the same folder:
    train.bin / val.bin   the text as a list of token ids (90% train, 10% validation)
    meta.pkl              the vocabulary, so we can turn ids back into characters
"""
import os
import sys
import pickle
import urllib.request
import numpy as np

name = sys.argv[1] if len(sys.argv) > 1 else 'shakespeare_char'
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
input_path = os.path.join(folder, 'input.txt')

if not os.path.exists(input_path):
    if name == 'shakespeare_char':
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        print(f"downloading {url}")
        os.makedirs(folder, exist_ok=True)
        urllib.request.urlretrieve(url, input_path)
    else:
        raise SystemExit(f"Put your text in {input_path} first.")

with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
    data = f.read()
print(f"length of dataset in characters: {len(data):,}")
if len(data) < 50_000:
    print("WARNING: that's a small dataset — the model will memorize it quickly. Aim for 500k+ characters.")

chars = sorted(set(data))
vocab_size = len(chars)
print("all the unique characters:", repr(''.join(chars)))
print(f"vocab size: {vocab_size:,}")
if vocab_size > 65535:
    raise SystemExit("Too many unique characters to store as uint16.")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

n = len(data)
train_ids = np.array([stoi[c] for c in data[:int(n * 0.9)]], dtype=np.uint16)
val_ids = np.array([stoi[c] for c in data[int(n * 0.9):]], dtype=np.uint16)
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

train_ids.tofile(os.path.join(folder, 'train.bin'))
val_ids.tofile(os.path.join(folder, 'val.bin'))
with open(os.path.join(folder, 'meta.pkl'), 'wb') as f:
    pickle.dump({'vocab_size': vocab_size, 'itos': itos, 'stoi': stoi}, f)
print(f"saved to {folder}/")
