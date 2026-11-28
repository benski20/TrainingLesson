"""
Generate text from a model you trained with train.py.

Examples:
    python sample.py --out_dir=out-shakespeare
    python sample.py --out_dir=out-shakespeare --start="ROMEO:" --temperature=1.2 --num_samples=3
    python sample.py --out_dir=out-shakespeare --start=FILE:prompt.txt
"""
import os
import pickle
from contextlib import nullcontext
import torch
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
out_dir = 'out-shakespeare'  # folder that holds ckpt.pt
start = "\n"             # the prompt. Use "FILE:prompt.txt" to read it from a file
num_samples = 3          # how many separate samples to generate
max_new_tokens = 500     # characters to generate per sample
temperature = 0.8        # < 1.0 = safer/more repetitive, > 1.0 = wilder/more random
top_k = 200              # only pick from the top_k most likely next characters
seed = 1337
device = 'auto'
exec(open('configurator.py').read())  # overrides from command line
# -----------------------------------------------------------------------------

if device == 'auto':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
device_type = 'cuda' if 'cuda' in device else 'cpu'
torch.manual_seed(seed)
if device_type == 'cuda':
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    ctx = torch.amp.autocast(device_type='cuda', dtype=dtype)
else:
    ctx = nullcontext()

ckpt_path = os.path.join(out_dir, 'ckpt.pt')
if not os.path.exists(ckpt_path):
    raise SystemExit(f"No checkpoint at {ckpt_path}. Train first (python train.py) or pass --out_dir=...")
checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
model = GPT(GPTConfig(**checkpoint['model_args']))
state_dict = checkpoint['model']
for k in list(state_dict.keys()):
    if k.startswith('_orig_mod.'):
        state_dict[k[len('_orig_mod.'):]] = state_dict.pop(k)
model.load_state_dict(state_dict)
model.eval().to(device)

meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
with open(meta_path, 'rb') as f:
    meta = pickle.load(f)
stoi, itos = meta['stoi'], meta['itos']
decode = lambda l: ''.join(itos[i] for i in l)

if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start = start.replace('\\n', '\n')  # let "--start=ROMEO:\nJULIET:" work from the command line
unknown = sorted(set(c for c in start if c not in stoi))
if unknown:
    print(f"(skipping characters the model never saw in training: {''.join(unknown)!r})")
start_ids = [stoi[c] for c in start if c in stoi]
if not start_ids:  # empty prompt: start from the first character in the vocabulary
    start_ids = [stoi.get('\n', 0)]
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

print(f"Model trained for {checkpoint['iter_num']} iterations, val loss {float(checkpoint['best_val_loss']):.3f}\n")
with torch.no_grad(), ctx:
    for k in range(num_samples):
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        print(decode(y[0].tolist()))
        print('-' * 40)
