# The main classroom run: a ~10.7M-parameter "baby GPT" on Shakespeare.
# On a Kaggle T4 this takes about 15 minutes and reaches a val loss around 1.5,
# which produces convincing fake Shakespeare. (These are also train.py's defaults.)
out_dir = 'out-shakespeare'
dataset = 'shakespeare_char'
batch_size = 64
block_size = 256
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
learning_rate = 1e-3
max_iters = 3000
max_minutes = 18.0
