# Teacher guide

## ⚠️ Before class day (this is where lessons fail)

- [ ] **Every student needs a Kaggle account with a verified phone number.** Without it, Kaggle allows neither GPUs nor Internet in notebooks. Verification can take a few minutes and sometimes a retry, so have students do it in a class or as homework **before** the lesson. (Kaggle requires users to be 13 or older; check your school's policy on student accounts.)
- [ ] **Run the notebook yourself once, start to finish, on Kaggle**, and note how long Step 4 takes. If it's well over 15 minutes, lower `max_minutes` in `config/shakespeare.py` (the run will still finish with a usable model).
- [ ] Pick the accelerator **GPU T4 x2**, not P100. Recent PyTorch builds no longer support the P100. If a student ends up on one, `train.py` stops with a message telling them to switch.
- [ ] Free tier: about 30 GPU hours per week per account. One lesson uses about 0.5 hours, so this isn't a problem.
- [ ] Backup plan: if a few students can't get a GPU, pair them with a classmate, or have them run `config/tiny_fast.py --device=cpu --max_minutes=10` (gibberish-to-words still shows up, just slowly).

## 50-minute timeline

| Time | Students | Teacher talking points |
|---|---|---|
| 0–5 | Open Kaggle, import the notebook, set **GPU T4 x2** and **Internet On** | What is a language model? It predicts the next token. |
| 5–8 | Steps 1–3: check the GPU, clone, look at the data, tokenize | Tokenization: text → numbers. Our vocabulary is just 65 characters. |
| 8–25 | **Step 4: start training** (≈15 min, never more than 18). Project one student's live dashboard | While it trains: what the loss means (4.17 = random guessing), training vs. validation data, parameters, and what *attention* does. On the dashboard: the loss dropping below the random-guess line, the right answer climbing into the top guesses, names lighting up first in the confidence panel, and samples improving from random letters to words, speaker names, and play format. |
| 25–30 | Steps 5–6: read the finished dashboard, generate text | Read the loss curve. Is it overfitting? |
| 30–45 | Step 7 experiments: temperature (A), prompts (B), then **either** small model (C, 5 min) **or** own text (D, 6 min) | Temperature and randomness. Scale: compare the small and large models. Data shapes behavior. |
| 45–50 | Discussion questions at the bottom of the notebook | From this 10M-parameter model to models with hundreds of billions of parameters. |

**Tip:** Step 4 is the only long wait. Make sure everyone has started it by minute ~10. A student who starts late can lower the time with `!python train.py config/shakespeare.py --max_minutes=10`.

## What students should see

- Step 0 loss ≈ 4.2. The first sample is random characters.
- ~Step 500 (loss ~2.0): real-looking words, line breaks, `NAME:` headers.
- ~Step 3000 (val loss ~1.5): passable fake Shakespeare with names, dialogue, and some real words in sensible order.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No CUDA GPU found` / very slow | Settings → Accelerator → GPU T4 x2. Then *Run → Restart & clear outputs* and run from the top. |
| `git clone` fails / "Could not resolve host" | Settings → Internet → On (needs phone verification). |
| `This PyTorch build can't run on the Tesla P100` | Switch the accelerator to GPU T4 x2. |
| `Missing data/.../train.bin` | Run the `prepare_char.py` cell (Step 3) first. |
| `No checkpoint at out-.../ckpt.pt` | Training hasn't finished one evaluation yet, or `--out_dir` is wrong. |
| Kaggle session restarted | `/kaggle/working` survives a restart in the same session, so re-run the clone cell (it skips if the folder exists), then continue. To keep training: `!python train.py config/shakespeare.py --init_from=resume`. |
| `Your dataset is too small` (own text) | Use more text, or add `--block_size=64`. |

## Where to point curious students

- `model.py`: the whole GPT is about 300 lines. `CausalSelfAttention` is attention.
- Karpathy's video *"Let's build GPT: from scratch, in code, spelled out"* builds this exact model step by step.
