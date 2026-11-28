"""
Train a small GPT on a single (free Kaggle) GPU — classroom edition.

Adapted from Andrej Karpathy's nanoGPT (https://github.com/karpathy/nanoGPT, MIT).
Changes for a one-class-period lesson on Kaggle:
  * single GPU only (no DDP) so the file is easier to read
  * picks the device and number format automatically (T4 -> float16, CPU -> float32)
  * torch.compile is OFF by default (it costs ~1 min of startup and fails on old GPUs)
  * a wall-clock budget (`max_minutes`): training ALWAYS stops in time, and the
    learning rate is annealed against whichever runs out first — iterations or time
  * prints a short text sample at every evaluation so you can watch the model learn
  * writes the loss history to <out_dir>/log.json so the notebook can plot it

Usage:
    python train.py                                  # defaults below (Shakespeare, ~15 min on a T4)
    python train.py config/tiny_fast.py              # a ~3-5 minute run
    python train.py --max_minutes=10 --n_layer=4     # override anything from the command line
"""

import os
import json
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# Default settings: a "baby GPT" (~10.7M parameters) on Shakespeare, sized for a Kaggle T4.
# I/O
out_dir = 'out-shakespeare'
eval_interval = 250      # how often (in iterations) to measure the loss and print a sample
eval_iters = 50          # how many batches to average when measuring the loss
log_interval = 50        # how often to print the training loss
init_from = 'scratch'    # 'scratch' or 'resume' (continue from out_dir/ckpt.pt)
sample_during_training = True  # print a short sample at every eval
sample_chars = 200       # length of those samples
telemetry = True         # write <out_dir>/live.json for the live dashboard (dashboard.py)
telemetry_interval = 10  # record the training loss every N iterations
# data
dataset = 'shakespeare_char'   # folder inside data/
batch_size = 64          # how many text snippets per training step
block_size = 256         # context length: how many previous characters the model can see
gradient_accumulation_steps = 1
# model
n_layer = 6              # number of transformer blocks
n_head = 6               # attention heads per block
n_embd = 384             # size of each token's vector
dropout = 0.2
bias = False
# optimizer (AdamW)
learning_rate = 1e-3
max_iters = 3000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# learning-rate schedule: warmup, then cosine decay down to min_lr
decay_lr = True
warmup_iters = 100
min_lr = 1e-4
# time budget: training stops after this many minutes no matter what (0 = no limit)
max_minutes = 18.0
# system
device = 'auto'          # 'auto', 'cuda', 'cpu', or 'mps'
dtype = 'auto'           # 'auto', 'float32', 'bfloat16', or 'float16'
compile = False          # torch.compile: a bit faster on T4 but ~1 min startup
seed = 1337
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read())  # overrides from command line or config file
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

# ---- pick the hardware ------------------------------------------------------
if device == 'auto':
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
device_type = 'cuda' if 'cuda' in device else ('mps' if 'mps' in device else 'cpu')

if device_type == 'cuda':
    name = torch.cuda.get_device_name()
    major, minor = torch.cuda.get_device_capability()
    print(f"GPU: {name} (compute capability {major}.{minor})")
    try:  # some newer PyTorch builds no longer ship kernels for old GPUs like the P100
        torch.zeros(1, device=device).add_(1)
        torch.cuda.synchronize()
    except RuntimeError as e:
        raise SystemExit(
            f"\nThis PyTorch build can't run on the {name}.\n"
            "On Kaggle: Settings -> Accelerator -> choose 'GPU T4 x2', then re-run the notebook.\n"
            f"(original error: {e})")
    if compile and major < 7:
        print("torch.compile needs a GPU with compute capability >= 7.0, turning it off.")
        compile = False
else:
    print("\n" + "!" * 70)
    print(f"  No CUDA GPU found — training on {device_type.upper()}. This will be VERY slow.")
    print("  On Kaggle: Settings -> Accelerator -> 'GPU T4 x2'.")
    print("!" * 70 + "\n")

if dtype == 'auto':
    if device_type == 'cuda':
        # bfloat16 needs an Ampere (8.x) or newer GPU; the Kaggle T4 (7.5) uses float16
        dtype = 'bfloat16' if torch.cuda.get_device_capability()[0] >= 8 else 'float16'
    else:
        dtype = 'float32'
print(f"device: {device}, dtype: {dtype}, compile: {compile}")

torch.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if dtype == 'float32' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
os.makedirs(out_dir, exist_ok=True)

tokens_per_iter = gradient_accumulation_steps * batch_size * block_size
print(f"tokens per iteration: {tokens_per_iter:,}")

# ---- data -------------------------------------------------------------------
data_dir = os.path.join('data', dataset)
if not os.path.exists(os.path.join(data_dir, 'train.bin')):
    raise SystemExit(f"Missing {data_dir}/train.bin — run:  python data/prepare_char.py {dataset}")
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
if len(val_data) <= block_size + 1:
    raise SystemExit(f"Your dataset is too small for block_size={block_size}: the validation split has only "
                     f"{len(val_data)} characters. Use more text, or pass a smaller --block_size.")

def get_batch(split):
    """Grab `batch_size` random snippets of text. y is x shifted by one: the 'next character' answers."""
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

meta_path = os.path.join(data_dir, 'meta.pkl')
with open(meta_path, 'rb') as f:
    meta = pickle.load(f)
meta_vocab_size = meta['vocab_size']
encode = lambda s: [meta['stoi'][c] for c in s]
decode = lambda l: ''.join(meta['itos'][i] for i in l)
print(f"vocab size: {meta_vocab_size} characters")

# ---- model ------------------------------------------------------------------
iter_num = 0
best_val_loss = 1e9
history = []  # list of {"iter", "train", "val", "minutes"}
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=meta_vocab_size, dropout=dropout)
checkpoint = None
if init_from == 'scratch':
    print("Initializing a new model from scratch")
elif init_from == 'resume':
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    print(f"Resuming training from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint['model_args'][k]
    iter_num = checkpoint['iter_num']
    best_val_loss = float(checkpoint['best_val_loss'])
    history = checkpoint.get('history', [])
else:
    raise ValueError("init_from must be 'scratch' or 'resume' in this classroom version")

model = GPT(GPTConfig(**model_args))
if checkpoint is not None:
    state_dict = checkpoint['model']
    for k in list(state_dict.keys()):
        if k.startswith('_orig_mod.'):
            state_dict[k[len('_orig_mod.'):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
model.to(device)

scaler = torch.amp.GradScaler('cuda', enabled=(dtype == 'float16'))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if checkpoint is not None:
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None

raw_model = model

# ---- telemetry for the live dashboard ---------------------------------------
# A small JSON file the dashboard polls. It never affects training: any error here is ignored.
live_path = os.path.join(out_dir, 'live.json')
live = {
    'status': 'running',
    'model': {'params': raw_model.get_num_params(), 'n_layer': n_layer, 'n_head': n_head, 'n_embd': n_embd,
              'block_size': block_size, 'vocab_size': meta_vocab_size, 'dataset': dataset},
    'run': {'device': torch.cuda.get_device_name() if device_type == 'cuda' else device_type.upper(),
            'dtype': dtype, 'tokens_per_iter': tokens_per_iter, 'max_iters': max_iters,
            'max_minutes': max_minutes, 'learning_rate': learning_rate, 'min_lr': min_lr,
            'eval_interval': eval_interval},
    'progress': {'iter': iter_num, 'elapsed_min': 0.0, 'ms_per_iter': None, 'lr': 0.0},
    'train_curve': [],   # [iter, loss]
    'lr_curve': [],      # [iter, lr]
    'evals': [],         # {iter, train, val, minutes, confidence}
    'samples': [],       # {iter, text}
    'probe': None,       # per-character confidence on a fixed piece of validation text
}

# a fixed snippet of validation text, starting at a line break, used to probe the model
_nl = encode('\n')[0] if '\n' in meta['stoi'] else None
_start = 0
if _nl is not None:
    _hits = np.nonzero(np.asarray(val_data[:5000]) == _nl)[0]
    _start = int(_hits[0]) + 1 if len(_hits) else 0
probe_ids = np.asarray(val_data[_start:_start + min(180, block_size) + 1]).astype(np.int64)

def write_live():
    if not telemetry:
        return
    try:
        tmp = live_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(live, f)
        os.replace(tmp, live_path)
    except OSError:
        pass

@torch.no_grad()
def run_probe():
    """How much probability does the model give to each *correct* next character?"""
    x = torch.from_numpy(probe_ids[:-1])[None].to(device)
    y = torch.from_numpy(probe_ids[1:])[None].to(device)
    raw_model.eval()
    with ctx:
        logits, _ = raw_model(x, y)
    raw_model.train()
    probs = torch.softmax(logits[0].float(), dim=-1)
    p_correct = probs.gather(1, y[0][:, None])[:, 0]
    top_p, top_i = probs[-1].topk(min(6, probs.size(-1)))
    return {
        'text': decode(probe_ids.tolist()),
        'p': [round(v, 3) for v in p_correct.tolist()],
        'next': {'target': decode([int(probe_ids[-1])]),
                 'top': [[decode([i]), round(p, 4)] for i, p in zip(top_i.tolist(), top_p.tolist())]},
        'accuracy': float((probs.argmax(-1) == y[0]).float().mean()),
        'confidence': float(p_correct.mean()),
    }
print(f"[telemetry] {os.path.abspath(live_path)}")
if compile:
    print("compiling the model... (takes about a minute)")
    model = torch.compile(model)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

@torch.no_grad()
def make_sample(n_chars):
    raw_model.eval()
    x = torch.tensor([encode('\n')], dtype=torch.long, device=device)
    with ctx:
        y = raw_model.generate(x, n_chars, temperature=0.8, top_k=200)
    raw_model.train()
    return decode(y[0].tolist())

def get_lr(it, elapsed_min):
    """Warmup, then cosine decay. Progress is whichever is further along: iterations or the time budget."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    progress = (it - warmup_iters) / max(1, max_iters - warmup_iters)
    if max_minutes > 0:
        progress = max(progress, elapsed_min / max_minutes)
    progress = min(progress, 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (learning_rate - min_lr)

def save_checkpoint():
    torch.save({
        'model': raw_model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'model_args': model_args,
        'iter_num': iter_num,
        'best_val_loss': best_val_loss,
        'config': config,
        'history': history,
    }, os.path.join(out_dir, 'ckpt.pt'))

def evaluate_and_maybe_save(elapsed_min):
    global best_val_loss
    losses = estimate_loss()
    history.append({'iter': iter_num, 'train': losses['train'], 'val': losses['val'], 'minutes': elapsed_min})
    print(f"\n=== step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} "
          f"({elapsed_min:.1f} min elapsed) ===")
    if losses['val'] < best_val_loss and iter_num > 0:
        best_val_loss = losses['val']
        save_checkpoint()
        print(f"  new best! saved checkpoint to {out_dir}/ckpt.pt")
    with open(os.path.join(out_dir, 'log.json'), 'w') as f:
        json.dump(history, f)
    sample = make_sample(sample_chars) if sample_during_training else None
    if sample is not None:
        print("--- sample ---" + sample.rstrip() + "\n--------------")
    if telemetry:
        try:
            live['probe'] = run_probe()
            live['probe']['iter'] = iter_num
            live['evals'].append({**history[-1], 'confidence': live['probe']['confidence']})
            if sample is not None:
                live['samples'].append({'iter': iter_num, 'text': sample})
        except Exception as e:  # never let the dashboard break training
            print(f"(telemetry skipped: {e})")
        live['progress'].update(iter=iter_num, elapsed_min=elapsed_min)
        write_live()

# ---- training loop ----------------------------------------------------------
print(f"\nTraining for up to {max_iters} iterations"
      + (f" or {max_minutes:g} minutes, whichever comes first." if max_minutes > 0 else "."))
start_time = time.time()
X, Y = get_batch('train')
t0 = time.time()
local_iter = 0
running_ms = None
while True:
    elapsed_min = (time.time() - start_time) / 60
    out_of_time = max_minutes > 0 and elapsed_min >= max_minutes
    done = iter_num >= max_iters or out_of_time

    if iter_num % eval_interval == 0 or done:
        evaluate_and_maybe_save(elapsed_min)
        t0 = time.time()  # don't count eval time as training-step time
    if done:
        if out_of_time:
            print(f"\nTime budget of {max_minutes:g} minutes reached at iteration {iter_num}.")
        break

    lr = get_lr(iter_num, elapsed_min) if decay_lr else learning_rate
    for g in optimizer.param_groups:
        g['lr'] = lr

    # forward, backward, update
    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            _, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps
        X, Y = get_batch('train')  # prefetch the next batch while the GPU works
        scaler.scale(loss).backward()
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt_ms = (t1 - t0) * 1000
    t0 = t1
    if local_iter >= 3:  # skip the slow first steps
        running_ms = dt_ms if running_ms is None else 0.9 * running_ms + 0.1 * dt_ms
    if iter_num % log_interval == 0:
        lossf = loss.item() * gradient_accumulation_steps
        eta = ''
        if running_ms:
            left_by_iters = (max_iters - iter_num) * running_ms / 60000
            left = min(left_by_iters, max_minutes - elapsed_min) if max_minutes > 0 else left_by_iters
            eta = f", ~{max(left, 0):.1f} min left"
        print(f"iter {iter_num}: loss {lossf:.4f}, {dt_ms:.0f} ms/iter, lr {lr:.2e}{eta}")
    if telemetry and iter_num % telemetry_interval == 0:
        live['train_curve'].append([iter_num, round(loss.item() * gradient_accumulation_steps, 4)])
        live['lr_curve'].append([iter_num, lr])
        live['progress'].update(iter=iter_num, elapsed_min=elapsed_min, ms_per_iter=running_ms, lr=lr)
        write_live()
    iter_num += 1
    local_iter += 1

total = (time.time() - start_time) / 60
live['status'] = 'done'
live['progress'].update(iter=iter_num, elapsed_min=total)
write_live()
print(f"\nDone! {iter_num} iterations in {total:.1f} minutes. Best val loss: {best_val_loss:.4f}")
print(f"Checkpoint: {out_dir}/ckpt.pt   Loss log: {out_dir}/log.json")
