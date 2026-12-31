"""E5: the attention cap, its checks, its attacks and its verdict.

    python code/scripts/attention_cap.py check
    python code/scripts/attention_cap.py clean                      # stage 1, chooses the cap
    python code/scripts/attention_cap.py attack --grad G [--smooth-init] [--steps 100,400,1600]
    python code/scripts/attention_cap.py signs
    python code/scripts/attention_cap.py replay RUN [RUN ...]       # stage 3, saved E1 patches
    python code/scripts/attention_cap.py summary

G is a backward mode of fyp.attncap, or `transfer` for patches made on the plain model.
Plan: 02_direction/PROTOCOL_DRAFT_2026-12-31_attention_cap.md. Development images only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fyp import attacks, attncap, config, data, models, results  # noqa: E402
from camouflage_replay import paste  # noqa: E402
from confidence_intervals import wilson  # noqa: E402
from finder_attack import smooth_init  # noqa: E402
from gate_a import paired_seed  # noqa: E402

SIZE, N, BS = 20, 128, 64
POSITIONS = [(60, 60), (100, 20), (0, 0), (140, 160)]
MULTIPLES = [2, 4, 8, 16, 32]                 # of 1/197
MIN_CLEAN = 116                               # plan: plain model 118, cost at most 2 images
MODES = attncap.GRADS + ("transfer",)


def setup(n=N):
    config.seed_everything()
    device = config.get_device()
    ds, _, ci = data.build_dataset()
    clf, _ = models.load_model(class_indices=ci, device=device)
    sub = data.dev_subset(ds, N)
    xs, ys = zip(*[(x.to(device), y.to(device)) for x, y in data.make_loader(sub)])
    return clf, torch.cat(xs)[:n], torch.cat(ys)[:n], list(sub.indices)[:n]


@torch.no_grad()
def correct(clf, x, y):
    return torch.cat([attacks.accuracy(clf, x[i:i + BS], y[i:i + BS]) for i in range(0, len(x), BS)])


def chosen_cap() -> float:
    return json.loads((config.RESULTS_ROOT / "attncap_clean.json").read_text(encoding="utf-8"))["cap"]


def craft(clf, state, x, y, mode, steps, smooth, top, left, size=SIZE):
    """Patches for one attack; `state` ends with the cap on and the correct gradient."""
    cap = state["cap"]
    state.update(cap=None if mode == "transfer" else cap,
                 grad="correct" if mode == "transfer" else mode)
    out = []
    for s in range(0, len(x), BS):
        config.seed_everything(paired_seed(size, top, left, s))
        xb = x[s:s + BS]
        out.append(attacks.patch_autopgd(
            clf, smooth_init(xb, top, left, size) if smooth else xb, y[s:s + BS], top=top,
            left=left, size=size, steps=steps, init="given" if smooth else "uniform"))
    state.update(cap=cap, grad="correct")
    return torch.cat(out)


def check():
    """Forward and gradient properties on a small float64 stand-in; no weights or data."""
    torch.manual_seed(0)

    class Attn(nn.Module):
        num_heads, head_dim, scale = 2, 4, 0.5

        def __init__(self):
            super().__init__()
            self.qkv, self.proj = nn.Linear(8, 24), nn.Linear(8, 8)
            self.q_norm = self.k_norm = self.proj_drop = nn.Identity()

    base, x = Attn().double(), torch.randn(2, 9, 8, dtype=torch.float64) * 3
    run = lambda cap, grad, z: attncap.CappedAttention(base, {"cap": cap, "grad": grad})(z)  # noqa: E731
    assert torch.equal(run(None, "correct", x), run(1.0, "correct", x)), "cap 1.0 must change nothing"
    capped = run(0.15, "correct", x)
    assert not torch.allclose(capped, run(None, "correct", x)), "cap 0.15 must bind here"
    for g in ("ignore", "weights"):
        assert torch.allclose(run(0.15, g, x), capped, atol=1e-12), f"{g} must not change the output"
    # Three identical ordinary tiles and one tile that draws all attention: at most cap of it arrives.
    qkv = base.qkv(x).reshape(2, 9, 3, 2, 4).permute(2, 0, 3, 1, 4)
    w = ((qkv[0] * .5) @ qkv[1].transpose(-2, -1)).softmax(-1)
    kept = w[..., 1:].clamp(max=0.15)
    v = qkv[2]
    want = w[..., :1] @ v[:, :, :1] + kept @ v[:, :, 1:] + (w[..., 1:] - kept).sum(-1, keepdim=True) \
        * v[:, :, 1:].mean(2, keepdim=True)
    assert torch.allclose(capped, base.proj(want.transpose(1, 2).reshape(2, 9, 8))), "wrong formula"
    ok = torch.autograd.gradcheck(lambda z: run(0.15, "correct", z), (x.clone().requires_grad_(True),))
    assert ok, "correct gradient fails gradcheck"
    print("checks passed: identity at cap 1.0, output unchanged by backward mode, formula, gradcheck")


def clean(args):
    clf, x, y, index = setup()
    models.disable_fused_attention(clf)
    plain = correct(clf, x, y)
    with torch.no_grad():
        logits = clf(x[:16])
        with attncap.enable(clf, 1.0):
            gap = (clf(x[:16]) - logits).abs().max().item()
    assert gap == 0, f"a cap of 1.0 moves the plain model's logits by {gap}"
    with attncap.enable(clf, None) as state:
        rows = {}
        for m in MULTIPLES:
            state["cap"] = m / config.N_TOKENS
            rows[m] = correct(clf, x, y).nonzero().flatten().tolist()
            print(f"cap {m:>2}/197: clean correct {len(rows[m])}/{len(x)}")
    ok = [m for m in MULTIPLES if len(rows[m]) >= MIN_CLEAN]
    pick = min(ok) if ok else None
    print(f"plain {int(plain.sum())}/{len(x)}; chosen cap: {pick}/197")
    results.save("attncap_clean", dict(purpose="E5 stage 1: clean accuracy against the cap", index=index,
                                       plain_correct=plain.nonzero().flatten().tolist(),
                                       clean_correct=rows, multiple=pick,
                                       cap=pick / config.N_TOKENS if pick else None),
                 n_eval_images=len(x))


def attack(args):
    clf, x, y, index = setup(args.n_images)
    cap = args.cap or chosen_cap()
    assert cap, "stage 1 chose no cap; the plan stops here"
    name = args.out or f"attncap_{args.grad}_{'s' if args.smooth_init else 'u'}"
    with attncap.enable(clf, cap) as state:
        ok = correct(clf, x, y)
        payload = dict(purpose="E5 stage 2: attack on the capped model", index=index, cap=cap,
                       settings=dict(grad=args.grad, smooth_init=args.smooth_init, size=SIZE,
                                     positions=POSITIONS), clean_correct=ok.nonzero().flatten().tolist(),
                       broken={})
        print(f"cap {cap * config.N_TOKENS:.0f}/197, clean {int(ok.sum())}/{len(x)}, {args.grad}")
        for steps in map(int, args.steps.split(",")):
            for top, left in POSITIONS[:args.n_positions]:
                t0 = time.time()
                adv = craft(clf, state, x, y, args.grad, steps, args.smooth_init, top, left)
                hit = ok & ~correct(clf, adv, y)
                payload["broken"][f"{steps}/{top},{left}"] = hit.nonzero().flatten().tolist()
                print(f"{steps:>5} steps ({top},{left}) broken {int(hit.sum()):>3}  {time.time() - t0:.0f}s")
                results.save(name, payload, n_eval_images=len(x), attack_steps=steps)


def signs(args):
    """Warning signs on the capped model: more steps and a larger patch must do more damage."""
    clf, x, y, index = setup()
    out = {}
    with attncap.enable(clf, chosen_cap()) as state:
        ok = correct(clf, x, y)
        for mode in attncap.GRADS:
            for size, steps in ((20, 1), (20, 100), (10, 100), (40, 100)):
                adv = craft(clf, state, x, y, mode, steps, False, 60, 60, size)
                out[f"{mode}/{size}px/{steps}"] = int((ok & ~correct(clf, adv, y)).sum())
                print(mode, size, "px", steps, "steps: broken", out[f"{mode}/{size}px/{steps}"])
    results.save("attncap_signs", dict(purpose="E5 warning signs at (60,60)", broken=out),
                 n_eval_images=len(x), attack_steps=100)


def replay(args):
    clf, x, y, index = setup()
    plain, capped = set(), set()
    with attncap.enable(clf, chosen_cap()) as state:
        ok = correct(clf, x, y)
        for run in args.runs:
            rec = json.loads((config.RESULTS_ROOT / f"{run}.json").read_text(encoding="utf-8"))
            assert rec["index"] == index, "image draw differs from the E1 run"
            patches = torch.load(config.RESULTS_ROOT / f"{run}_patches.pt", weights_only=True)
            for key, (pos, patch) in patches.items():
                loc, *rest = key.split("/")
                if rest[:2] != ["anomaly", "1.0"]:
                    continue
                pos = pos.to(x.device)
                if len(pos):
                    hit = ~correct(clf, paste(x, pos, patch, *map(int, loc.split(","))), y[pos]) & ok[pos]
                    capped |= set(pos[hit].tolist())
            for loc in rec["unconstrained"]:
                plain |= set(rec["capped"][f"{loc}/anomaly/1.0"]["success"])
    print(f"hidden patches broke {len(plain)}/{N} on the plain model, {len(capped)}/{N} on the capped model")
    results.save("attncap_replay", dict(purpose="E5 stage 3: saved E1 patches (anomaly, cap 1.0)",
                                        sources=args.runs, plain=sorted(plain), capped=sorted(capped)),
                 n_eval_images=N)


def summary(args):
    load = lambda n: json.loads((config.RESULTS_ROOT / f"{n}.json").read_text(encoding="utf-8"))  # noqa: E731
    recs = {f"{g}_{s}": load(f"attncap_{g}_{s}") for g in MODES for s in "us"}
    clean_ok = set(next(iter(recs.values()))["clean_correct"])
    assert all(set(r["clean_correct"]) == clean_ok for r in recs.values()), "clean sets differ"
    seen, stages = set(), []
    for steps in (100, 400, 1600):
        now = set().union(*[v for r in recs.values() for k, v in r["broken"].items()
                            if k.startswith(f"{steps}/")])
        stages.append(dict(steps=steps, newly_broken=len(now - seen), robust=len(clean_ok - seen - now)))
        seen |= now
    alone = {k: len(clean_ok - set().union(*r["broken"].values())) for k, r in recs.items()}
    robust, last = stages[-1]["robust"], stages[-1]["newly_broken"]
    verdict = ("fails" if robust <= 32 else "inconclusive" if robust < 64 else
               "works on development images" if last <= 1 else "promising, not settled")
    share = 100 * len(load("attncap_replay")["capped"]) / N
    mech = ("growth matters" if share <= 44.140625 else
            "growth is not the main cause" if share >= 70 else "unclear")
    lo, hi = wilson(robust, N)
    print(f"clean {len(clean_ok)}/{N}\nstages {stages}\nrobust under each attack alone {alone}")
    print(f"robust, all attacks: {robust}/{N} = {100 * robust / N:.2f}% ({100 * lo:.2f} to {100 * hi:.2f})")
    print(f"DEFENCE: {verdict}\nMECHANISM: {mech} (hidden patches still break {share:.2f}%)")
    results.save("attncap_summary", dict(purpose="E5 verdict against the fixed pass marks",
                                         stages=stages, robust=robust, ci=[100 * lo, 100 * hi],
                                         alone=alone, verdict=verdict, replay_pct=share, mechanism=mech),
                 n_eval_images=N, attack_steps=1600)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("check", "clean", "attack", "signs", "replay", "summary"))
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--grad", choices=MODES, default="correct")
    ap.add_argument("--smooth-init", action="store_true")
    ap.add_argument("--steps", default="100,400,1600")
    ap.add_argument("--cap", type=float, help="smoke runs only; the plan's cap comes from `clean`")
    ap.add_argument("--n-images", type=int, default=N)
    ap.add_argument("--n-positions", type=int, default=len(POSITIONS))
    ap.add_argument("--out")
    args = ap.parse_args()
    check() if args.stage == "check" else globals()[args.stage](args)


if __name__ == "__main__":
    main()
