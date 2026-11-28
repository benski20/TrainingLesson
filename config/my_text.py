# Train on your own text: put it in data/my_text/input.txt, then
#   python data/prepare_char.py my_text
#   python train.py config/my_text.py
# Same model size as the tiny run so it finishes in ~5 minutes; raise max_minutes for better results.
out_dir = 'out-my-text'
dataset = 'my_text'
batch_size = 64
block_size = 128
n_layer = 4
n_head = 4
n_embd = 192
dropout = 0.1
learning_rate = 1.5e-3
max_iters = 2500
eval_interval = 250
max_minutes = 6.0
