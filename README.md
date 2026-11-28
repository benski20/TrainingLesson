# Train a GPT in one class period

A classroom version of Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), changed so that high school students can train a small language model from scratch on a **free Kaggle GPU** and have it writing fake Shakespeare **within one 50-minute class**.

## Quick start (students)

1. Go to [kaggle.com](https://www.kaggle.com) → **Create → New Notebook → File → Import Notebook**, and paste this repo's notebook URL:
   `https://github.com/benski20/TrainingLesson/blob/main/train_gpt_kaggle.ipynb`
2. Open **Settings** on the right side: set **Accelerator → GPU T4 x2** and turn **Internet → On**.
3. Run the cells in order with **Shift + Enter**.

Or from any terminal with a GPU:

```bash
git clone https://github.com/benski20/TrainingLesson.git && cd TrainingLesson
python data/prepare_char.py shakespeare_char
python train.py config/shakespeare.py
python sample.py --out_dir=out-shakespeare --start="ROMEO:"
```

## Live training dashboard

In the notebook, `train('config/shakespeare.py')` (from `dashboard.py`) runs training and draws a live panel that refreshes every 2 seconds. It shows the loss curves against the random-guess baseline, the model's top next-character guesses, the learning-rate schedule, per-character confidence on held-out text, and a timeline of generated samples. It uses plain HTML/SVG with no extra packages. `show('out-shakespeare')` re-draws a finished run. `train.py` feeds it by writing `<out_dir>/live.json` (turn this off with `--telemetry=False`).

## What changed from nanoGPT

| | nanoGPT | This repo |
|---|---|---|
| GPU / precision | assumes A100, bfloat16, `torch.compile` | detects the GPU: T4 → float16 with GradScaler, compile off by default, a clear error on unsupported GPUs (P100) |
| Run length | fixed iteration count | **`max_minutes` time limit**: the run always stops in time, and the learning rate decays against whichever runs out first, iterations or minutes, so a slow GPU still ends with a finished model |
| Evaluation | 200 batches per eval (slow on a T4) | 50 batches, plus a **text sample at every eval** so students watch the model learn |
| Logging | wandb | `out_dir/log.json` and `live.json` → the live dashboard |
| Data | downloads at runtime, needs `requests` | Shakespeare is in the repo; `data/prepare_char.py <folder>` works on any text file |
| Code size | DDP, GPT-2 finetuning, OpenWebText | single GPU and character-level only, with more comments for beginners |

`model.py` is unchanged from nanoGPT, so the architecture students read about matches the original.

## Configs

| Config | Model | Time on a T4 (approx.) | Expected val loss |
|---|---|---|---|
| `config/shakespeare.py` (default) | 6 layers, 384 wide, ~10.7M params | ~15 min (stops by 18) | ~1.5 |
| `config/tiny_fast.py` | 4 layers, 128 wide, ~0.8M params | ~3–5 min | ~1.8–1.9 |
| `config/my_text.py` | 4 layers, 192 wide | ~6 min | depends on the text |

Any setting can be changed from the command line, e.g. `python train.py --max_minutes=10 --n_layer=4`.

See **[TEACHER_GUIDE.md](TEACHER_GUIDE.md)** for the lesson timeline and the setup checklist for before class.

## License

MIT. Original code © Andrej Karpathy (see `LICENSE`). Tiny Shakespeare dataset from [karpathy/char-rnn](https://github.com/karpathy/char-rnn).
