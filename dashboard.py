"""
Live training dashboard for Jupyter / Kaggle notebooks.

    from dashboard import train
    train('config/shakespeare.py')                 # runs train.py and shows a live dashboard
    train('config/tiny_fast.py', '--max_minutes=3') # any train.py arguments work

    from dashboard import show
    show('out-shakespeare')                        # re-draw the dashboard of a finished run

It reads <out_dir>/live.json, which train.py writes while it trains, and redraws a
self-contained HTML/SVG panel every couple of seconds. No extra packages needed.
"""
import os
import sys
import json
import html
import math
import time
import threading
import subprocess
from collections import deque

# ---- palette (dark surface; series colors validated for CVD separation) -----
SURFACE = '#1a1a19'
PANEL = '#20201f'
BORDER = '#2e2e2c'
GRID = '#2a2a28'
TEXT = '#f0efec'
TEXT_2 = '#c3c2b7'
MUTED = '#8c8b85'
TRAIN = '#3987e5'   # series 1 (blue)
VAL = '#d95926'     # series 2 (orange)
GOOD = '#0ca30c'
CRIT = '#d03b3b'

CSS = f"""
<style>
.ngd {{ background:{SURFACE}; color:{TEXT}; border-radius:14px; padding:22px 24px 20px;
  font-family: Inter, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size:13px; line-height:1.45; max-width:1180px; box-sizing:border-box; }}
.ngd * {{ box-sizing:border-box; }}
.ngd .mono {{ font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
.ngd .hdr {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; }}
.ngd h2 {{ font-size:17px; font-weight:600; letter-spacing:-0.01em; margin:0; color:{TEXT}; }}
.ngd .sub {{ color:{MUTED}; margin-top:3px; font-size:12.5px; }}
.ngd .pill {{ display:inline-flex; align-items:center; gap:8px; padding:5px 11px; border-radius:999px;
  border:1px solid {BORDER}; color:{TEXT_2}; font-size:12px; white-space:nowrap; }}
.ngd .dot {{ width:8px; height:8px; border-radius:50%; }}
.ngd .dot.run {{ background:{GOOD}; box-shadow:0 0 0 0 {GOOD}88; animation:ngdpulse 1.6s infinite; }}
@keyframes ngdpulse {{ 0% {{ box-shadow:0 0 0 0 {GOOD}88; }} 70% {{ box-shadow:0 0 0 7px {GOOD}00; }} 100% {{ box-shadow:0 0 0 0 {GOOD}00; }} }}
.ngd .bar {{ height:3px; background:{GRID}; border-radius:2px; margin:18px 0 18px; overflow:hidden; }}
.ngd .bar > div {{ height:100%; background:{TRAIN}; border-radius:2px; transition:width .8s ease; }}
.ngd .kpis {{ display:grid; grid-template-columns:repeat(6, minmax(0,1fr)); gap:1px; background:{BORDER};
  border:1px solid {BORDER}; border-radius:10px; overflow:hidden; }}
.ngd .kpi {{ background:{PANEL}; padding:12px 14px; }}
.ngd .kpi .l {{ color:{MUTED}; font-size:11px; text-transform:uppercase; letter-spacing:.06em; }}
.ngd .kpi .v {{ font-size:21px; font-weight:600; margin-top:3px; letter-spacing:-0.02em; font-variant-numeric:tabular-nums; }}
.ngd .kpi .v small {{ font-size:12px; color:{MUTED}; font-weight:500; margin-left:3px; letter-spacing:0; }}
.ngd .grid2 {{ display:grid; grid-template-columns: minmax(0,1.75fr) minmax(0,1fr); gap:14px; margin-top:14px; }}
.ngd .card {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; padding:14px 16px; min-width:0; }}
.ngd .ct {{ font-size:12.5px; font-weight:600; color:{TEXT}; }}
.ngd .cs {{ font-size:11.5px; color:{MUTED}; margin:2px 0 10px; }}
.ngd .legend {{ display:flex; gap:16px; font-size:11.5px; color:{TEXT_2}; margin-bottom:4px; }}
.ngd .sw {{ display:inline-block; width:14px; height:2px; vertical-align:middle; margin-right:6px; border-radius:1px; }}
.ngd svg text {{ font-family: inherit; }}
.ngd .heat {{ font-size:12.5px; line-height:1.9; white-space:pre-wrap; word-break:break-all; color:{TEXT}; }}
.ngd .heat span {{ border-radius:2px; padding:1px 0; }}
.ngd .scale {{ display:flex; align-items:center; gap:8px; font-size:11px; color:{MUTED}; margin-top:10px; }}
.ngd .scale .g {{ width:120px; height:6px; border-radius:3px;
  background:linear-gradient(90deg, rgba(57,135,229,.04), rgba(57,135,229,.9)); }}
.ngd .tl {{ display:flex; flex-direction:column; gap:0; }}
.ngd .tl .row {{ display:grid; grid-template-columns:62px minmax(0,1fr); gap:12px; padding:7px 0;
  border-top:1px solid {GRID}; }}
.ngd .tl .row:first-child {{ border-top:none; }}
.ngd .tl .step {{ color:{MUTED}; font-size:11px; padding-top:1px; font-variant-numeric:tabular-nums; }}
.ngd .tl .txt {{ color:{TEXT_2}; font-size:12px; white-space:pre-wrap; overflow:hidden;
  display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; }}
.ngd .tl .row.latest .txt {{ color:{TEXT}; -webkit-line-clamp:7; }}
.ngd .console {{ margin-top:14px; background:#141413; border:1px solid {BORDER}; border-radius:10px;
  padding:10px 14px; font-size:11.5px; color:{MUTED}; white-space:pre-wrap; max-height:150px; overflow:hidden; }}
.ngd .err {{ color:{CRIT}; }}
.ngd .foot {{ color:{MUTED}; font-size:11px; margin-top:12px; display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; }}
@media (max-width: 860px) {{
  .ngd .kpis {{ grid-template-columns:repeat(3, minmax(0,1fr)); }}
  .ngd .grid2 {{ grid-template-columns:minmax(0,1fr); }}
}}
</style>
"""

esc = html.escape


def _fmt_int(n):
    return f"{n:,}"


def _fmt_params(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def _vis(ch):
    """Make invisible characters visible in labels."""
    return {' ': '␣', '\n': '↵', '\t': '⇥'}.get(ch, ch)


def _ema(values, alpha=0.3):
    out, m = [], None
    for v in values:
        m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(m)
    return out


def _nice_ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    t = math.ceil(lo / step) * step
    ticks = []
    while t <= hi + 1e-9:
        ticks.append(round(t, 10))
        t += step
    return ticks


# ---- charts -----------------------------------------------------------------
def loss_chart(d):
    W, H = 720, 350
    L, R, T, B = 44, 92, 12, 30
    pw, ph = W - L - R, H - T - B
    train = d.get('train_curve', [])
    evals = d.get('evals', [])
    vocab = d['model']['vocab_size']
    baseline = math.log(vocab)
    max_iter = max(d['run']['max_iters'], 1)
    ys = [p[1] for p in train] + [e['val'] for e in evals] + [e['train'] for e in evals]
    y_hi = max([baseline + 0.25] + [min(y, baseline + 1.5) for y in ys])
    y_lo = max(0.0, min(ys + [baseline]) - 0.25) if ys else 0.0
    y_lo = math.floor(y_lo * 2) / 2
    x = lambda i: L + pw * i / max_iter
    y = lambda v: T + ph * (1 - (min(v, y_hi) - y_lo) / (y_hi - y_lo))

    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Loss curve">']
    for t in _nice_ticks(y_lo, y_hi, 5):
        s.append(f'<line x1="{L}" x2="{L + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{L - 8}" y="{y(t) + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{t:g}</text>')
    for t in _nice_ticks(0, max_iter, 6):
        s.append(f'<text x="{x(t):.1f}" y="{H - 8}" fill="{MUTED}" font-size="11" text-anchor="middle">{int(t):,}</text>')
    s.append(f'<line x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}" stroke="{BORDER}" stroke-width="1"/>')
    # baseline: a model guessing uniformly over the vocabulary
    yb = y(baseline)
    s.append(f'<line x1="{L}" x2="{L + pw}" y1="{yb:.1f}" y2="{yb:.1f}" stroke="{MUTED}" stroke-width="1" stroke-dasharray="3 4"/>')
    s.append(f'<text x="{L + pw + 8}" y="{yb + 4:.1f}" fill="{MUTED}" font-size="11">random {baseline:.2f}</text>')

    labels = []
    if len(train) > 1:
        raw = ' '.join(f'{x(i):.1f},{y(v):.1f}' for i, v in train)
        s.append(f'<polyline points="{raw}" fill="none" stroke="{TRAIN}" stroke-opacity=".22" stroke-width="1"/>')
        sm = _ema([v for _, v in train])
        pts = ' '.join(f'{x(i):.1f},{y(v):.1f}' for (i, _), v in zip(train, sm))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{TRAIN}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        labels.append((y(sm[-1]), TRAIN, f'train {sm[-1]:.3f}', x(train[-1][0])))
        # invisible hover targets with native tooltips
        stride = max(1, len(train) // 60)
        for (i, v), m in list(zip(train, sm))[::stride]:
            s.append(f'<circle cx="{x(i):.1f}" cy="{y(m):.1f}" r="7" fill="transparent"><title>step {i:,} · train loss {m:.3f} (raw {v:.3f})</title></circle>')
    if evals:
        pts = ' '.join(f'{x(e["iter"]):.1f},{y(e["val"]):.1f}' for e in evals)
        if len(evals) > 1:
            s.append(f'<polyline points="{pts}" fill="none" stroke="{VAL}" stroke-width="2" stroke-linejoin="round"/>')
        for e in evals:
            s.append(f'<circle cx="{x(e["iter"]):.1f}" cy="{y(e["val"]):.1f}" r="4" fill="{VAL}" stroke="{PANEL}" stroke-width="2">'
                     f'<title>step {e["iter"]:,} · val loss {e["val"]:.3f} · train {e["train"]:.3f}</title></circle>')
        labels.append((y(evals[-1]['val']), VAL, f'val {evals[-1]["val"]:.3f}', x(evals[-1]['iter'])))
    # direct end labels, nudged apart so they never collide
    labels.sort()
    for k in range(1, len(labels)):
        if labels[k][0] - labels[k - 1][0] < 14:
            labels[k] = (labels[k - 1][0] + 14,) + labels[k][1:]
    for ly, color, text, lx in labels:
        s.append(f'<circle cx="{L + pw + 12}" cy="{ly:.1f}" r="3" fill="{color}"/>')
        s.append(f'<text x="{L + pw + 20}" y="{ly + 4:.1f}" fill="{TEXT}" font-size="11.5" font-weight="500">{esc(text)}</text>')
    # "now" marker
    it = d['progress']['iter']
    if d.get('status') == 'running' and it > 0:
        s.append(f'<line x1="{x(it):.1f}" x2="{x(it):.1f}" y1="{T}" y2="{T + ph}" stroke="{TEXT_2}" stroke-opacity=".25" stroke-width="1"/>')
    s.append('</svg>')
    return ''.join(s)


def lr_chart(d):
    W, H = 360, 120
    L, R, T, B = 44, 22, 10, 22
    pw, ph = W - L - R, H - T - B
    pts = d.get('lr_curve', [])
    lr_max = d['run']['learning_rate']
    max_iter = max(d['run']['max_iters'], 1)
    x = lambda i: L + pw * i / max_iter
    y = lambda v: T + ph * (1 - v / lr_max)
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Learning rate">']
    for t in (0, lr_max / 2, lr_max):
        s.append(f'<line x1="{L}" x2="{L + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{L - 6}" y="{y(t) + 4:.1f}" fill="{MUTED}" font-size="10" text-anchor="end">{t:.0e}</text>')
    for t in _nice_ticks(0, max_iter, 3):
        s.append(f'<text x="{x(t):.1f}" y="{H - 6}" fill="{MUTED}" font-size="10" text-anchor="middle">{int(t):,}</text>')
    if len(pts) > 1:
        line = ' '.join(f'{x(i):.1f},{y(v):.1f}' for i, v in pts)
        area = f'{x(pts[0][0]):.1f},{y(0):.1f} ' + line + f' {x(pts[-1][0]):.1f},{y(0):.1f}'
        s.append(f'<polygon points="{area}" fill="{TRAIN}" fill-opacity=".10"/>')
        s.append(f'<polyline points="{line}" fill="none" stroke="{TRAIN}" stroke-width="2" stroke-linejoin="round"/>')
        i, v = pts[-1]
        s.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{TRAIN}" stroke="{PANEL}" stroke-width="2"><title>step {i:,} · lr {v:.2e}</title></circle>')
    s.append('</svg>')
    return ''.join(s)


def next_char_panel(d):
    p = d.get('probe')
    if not p:
        return f'<div class="cs">Waiting for the first evaluation…</div>'
    ctx = p['text'][:-1][-46:]
    target = p['next']['target']
    rows = []
    for ch, prob in p['next']['top']:
        hit = ch == target
        color = TRAIN if hit else '#4a4a47'
        rows.append(
            f'<div style="display:grid;grid-template-columns:26px minmax(0,1fr) 48px;align-items:center;gap:10px;margin:5px 0" title="{esc(repr(ch))}: {prob * 100:.1f}%">'
            f'<span class="mono" style="color:{TEXT if hit else TEXT_2};text-align:center;font-size:13px">{esc(_vis(ch))}</span>'
            f'<span style="height:8px;background:{GRID};border-radius:4px;overflow:hidden">'
            f'<span style="display:block;height:100%;width:{max(prob * 100, 0.8):.1f}%;background:{color};border-radius:0 4px 4px 0;transition:width .8s ease"></span></span>'
            f'<span style="color:{TEXT_2};text-align:right;font-variant-numeric:tabular-nums">{prob * 100:.1f}%</span></div>')
    shown = esc(ctx).replace('\n', f'<span style="color:{MUTED}">↵</span>')
    return (f'<div class="mono" style="font-size:12px;color:{TEXT_2};background:#171716;border:1px solid {GRID};'
            f'border-radius:8px;padding:8px 10px;margin-bottom:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;direction:rtl;text-align:left">'
            f'<bdi>{shown}<span style="display:inline-block;width:7px;height:14px;background:{TRAIN};vertical-align:-2px;margin-left:2px"></span></bdi></div>'
            + ''.join(rows)
            + f'<div class="cs" style="margin:8px 0 0">Correct next character: <span class="mono" style="color:{TEXT}">{esc(_vis(target))}</span>'
              f' · highlighted when it is among the model\'s top guesses</div>')


def heat_panel(d):
    p = d.get('probe')
    if not p:
        return ''
    text, probs = p['text'], p['p']
    out = [f'<span style="color:{MUTED}">↵</span>\n' if text[0] == '\n' else esc(text[0])]
    for ch, pr in zip(text[1:], probs):
        a = 0.04 + 0.86 * pr
        glyph = '↵\n' if ch == '\n' else esc(ch)
        out.append(f'<span style="background:rgba(57,135,229,{a:.2f})" title="{esc(repr(ch))} · {pr * 100:.0f}%">{glyph}</span>')
    return (f'<div class="heat mono">{"".join(out)}</div>'
            f'<div class="scale"><span>surprised</span><span class="g"></span><span>confident</span>'
            f'<span style="margin-left:auto">top-1 accuracy <b style="color:{TEXT}">{p["accuracy"] * 100:.0f}%</b>'
            f' · mean p(correct) <b style="color:{TEXT}">{p["confidence"] * 100:.0f}%</b></span></div>')


def timeline_panel(d):
    samples = d.get('samples', [])
    if not samples:
        return f'<div class="cs">Samples appear at every evaluation.</div>'
    picks = samples[::-1]
    if len(picks) > 5:  # latest three, plus the very first for contrast
        picks = picks[:4] + [picks[-1]]
    rows = []
    for k, sm in enumerate(picks):
        txt = sm['text'].strip('\n')
        rows.append(f'<div class="row{" latest" if k == 0 else ""}"><div class="step">step {sm["iter"]:,}</div>'
                    f'<div class="txt mono">{esc(txt)}</div></div>')
    return f'<div class="tl">{"".join(rows)}</div>'


# ---- page -------------------------------------------------------------------
def render(d, console=None, error=None):
    if not d:
        body = f'<div class="hdr"><div><h2>Starting training run…</h2><div class="sub">Loading data and building the model</div></div>' \
               f'<span class="pill"><span class="dot run"></span>Starting</span></div>'
        if error:
            body = body.replace('Starting training run…', 'Training did not start').replace(
                '<span class="dot run"></span>Starting', f'<span class="dot" style="background:{CRIT}"></span>Error')
            body += f'<div class="console mono err">{esc(error)}</div>'
        elif console:
            body += f'<div class="console mono">{esc(chr(10).join(console))}</div>'
        return CSS + f'<div class="ngd">{body}</div>'

    m, r, pr = d['model'], d['run'], d['progress']
    status = d.get('status', 'running')
    if error:
        status = 'failed'
    it, max_it = pr['iter'], r['max_iters']
    elapsed = pr['elapsed_min'] or 0.0
    budget = r['max_minutes']
    frac = max(it / max(max_it, 1), (elapsed / budget) if budget > 0 else 0)
    frac = 1.0 if status == 'done' else min(frac, 1.0)
    ms = pr.get('ms_per_iter')
    tok_s = (r['tokens_per_iter'] / (ms / 1000)) if ms else None
    if ms and status == 'running':
        left = (max_it - it) * ms / 60000
        if budget > 0:
            left = min(left, budget - elapsed)
        eta = f'{max(left, 0):.1f}<small>min</small>'
    else:
        eta = '—' if status != 'done' else '0.0<small>min</small>'
    evals = d.get('evals', [])
    train_now = _ema([v for _, v in d['train_curve']])[-1] if d.get('train_curve') else None
    best_val = min((e['val'] for e in evals), default=None)

    pill = {'running': f'<span class="dot run"></span>Training',
            'done': f'<span class="dot" style="background:{TEXT_2}"></span>Complete',
            'failed': f'<span class="dot" style="background:{CRIT}"></span>Stopped with an error'}[status]

    def kpi(label, value):
        return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>'

    kpis = ''.join([
        kpi('Step', f'{it:,}<small>/ {max_it:,}</small>'),
        kpi('Train loss', f'{train_now:.3f}' if train_now is not None else '—'),
        kpi('Best val loss', f'{best_val:.3f}' if best_val is not None else '—'),
        kpi('Throughput', f'{tok_s / 1000:.0f}K<small>tok/s</small>' if tok_s else '—'),
        kpi('Elapsed', f'{elapsed:.1f}<small>{"/ " + format(budget, "g") + " min" if budget > 0 else "min"}</small>'),
        kpi('Remaining', eta),
    ])

    spec = (f'{_fmt_params(m["params"])} parameters · {m["n_layer"]} layers · {m["n_head"]} heads · '
            f'd<sub>model</sub> {m["n_embd"]} · context {m["block_size"]} · vocab {m["vocab_size"]} · '
            f'{esc(r["device"])} · {r["dtype"]}')

    html_ = f"""
<div class="ngd">
  <div class="hdr">
    <div><h2>GPT training · {esc(m['dataset'])}</h2><div class="sub">{spec}</div></div>
    <span class="pill">{pill}</span>
  </div>
  <div class="bar"><div style="width:{frac * 100:.1f}%"></div></div>
  <div class="kpis">{kpis}</div>
  <div class="grid2">
    <div class="card">
      <div class="ct">Loss</div>
      <div class="cs">Cross-entropy of the next-character prediction. Lower is better.</div>
      <div class="legend"><span><span class="sw" style="background:{TRAIN}"></span>Train (smoothed)</span>
        <span><span class="sw" style="background:{VAL}"></span>Validation (unseen text)</span>
        <span><span class="sw" style="background:{MUTED};height:1px"></span>Uniform guess</span></div>
      {loss_chart(d)}
    </div>
    <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
      <div class="card">
        <div class="ct">Next-character prediction</div>
        <div class="cs">The model's top guesses for the character after the cursor</div>
        {next_char_panel(d)}
      </div>
      <div class="card">
        <div class="ct">Learning rate</div>
        <div class="cs">Warmup, then cosine decay to the end of the run</div>
        {lr_chart(d)}
      </div>
    </div>
  </div>
  <div class="grid2">
    <div class="card">
      <div class="ct">Confidence on held-out text</div>
      <div class="cs">Each character is shaded by the probability the model gave it before seeing it
        {f'· step {d["probe"]["iter"]:,}' if d.get('probe') else ''}</div>
      {heat_panel(d) or '<div class="cs">Waiting for the first evaluation…</div>'}
    </div>
    <div class="card">
      <div class="ct">Generated text over time</div>
      <div class="cs">Sampled at temperature 0.8, newest first</div>
      {timeline_panel(d)}
    </div>
  </div>
  {f'<div class="console mono err">{esc(error)}</div>' if error else ''}
  {f'<div class="console mono">{esc(chr(10).join(console))}</div>' if console else ''}
  <div class="foot"><span>{_fmt_int(r['tokens_per_iter'])} tokens per step · {_fmt_int(it * r['tokens_per_iter'])} tokens seen</span>
    <span>nanoGPT · classroom edition</span></div>
</div>"""
    return CSS + html_


# ---- notebook entry points --------------------------------------------------
def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def show(out_dir='out-shakespeare'):
    """Draw the dashboard for a run (finished or still going)."""
    from IPython.display import HTML, display
    d = _load(os.path.join(out_dir, 'live.json'))
    if d is None:
        print(f"No dashboard data in {out_dir}/live.json yet.")
        return
    display(HTML(render(d)))


def train(*args, refresh=2.0, console_lines=6, log_file='train_output.txt'):
    """Run `python train.py *args` and show a live dashboard while it trains.

    The full text output is saved to `log_file`. Interrupt the cell (■) to stop training.
    """
    from IPython.display import HTML, display
    cmd = [sys.executable, '-u', 'train.py', *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    tail = deque(maxlen=200)
    state = {'live': None}

    def reader():
        with open(log_file, 'w') as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                line = line.rstrip('\n')
                if line.startswith('[telemetry] '):
                    state['live'] = line[len('[telemetry] '):]
                tail.append(line)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    handle = display(HTML(render(None, ['$ ' + ' '.join(['python', 'train.py', *args])])), display_id=True)

    def console():
        lines = [l for l in tail if l.strip() and not l.startswith('[telemetry]')]
        return lines[-console_lines:]

    try:
        while proc.poll() is None:
            time.sleep(refresh)
            d = _load(state['live']) if state['live'] else None
            handle.update(HTML(render(d, console())))
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        th.join(timeout=2)
        d = _load(state['live']) if state['live'] else None
        handle.update(HTML(render(d, console(), error='Training stopped by you. The best checkpoint so far is saved.')))
        return
    th.join(timeout=5)
    d = _load(state['live']) if state['live'] else None
    err = None
    if proc.returncode != 0:
        err = f'train.py exited with code {proc.returncode}. Last lines:\n' + '\n'.join(list(tail)[-12:])
    handle.update(HTML(render(d, console() if err is None else None, error=err)))
