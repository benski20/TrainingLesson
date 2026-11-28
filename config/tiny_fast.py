# A tiny, fast model (~0.8M parameters) for quick experiments: about 3-5 minutes on a T4.
# The text will look Shakespeare-ish but much less coherent — good for comparing!
out_dir = 'out-tiny'
dataset = 'shakespeare_char'
batch_size = 64
block_size = 128
n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.0
learning_rate = 2e-3
max_iters = 2000
eval_interval = 200
max_minutes = 5.0
