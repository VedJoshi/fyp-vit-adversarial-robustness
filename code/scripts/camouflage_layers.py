"""E3: at each block, would the score still find the camouflaged patch, and point at it?

    python code/scripts/camouflage_layers.py OUT RUN [RUN ...]

RUN is an E1 output name with saved patches. Uses the unconstrained patches and the
patches capped at q = 1.0 for `anomaly` and `knnfar1`, on the plain model. At every block,
the same score is computed from that block's value vectors and two things are recorded:
rank, the share of other tiles scoring below the patch's highest tile, and coverage, whether
the centred block on the top-scoring tile covers the patch fully, partly or not at all.
Forward passes only. Writes results/OUT.json.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fyp import config, data, hooks, metrics, models, results, rsa  # noqa: E402
from camouflage_replay import paste  # noqa: E402

SCORES = ("anomaly", "knnfar1")
FULL, PARTIAL, MISS = "full", "partial", "miss"
RANK_BAR, FULL_BAR = 0.95, 0.5          # protocol: median rank >= 0.95 with full >= 50%


def coverage(anchor: torch.Tensor, top: int, left: int, size: int, window: int) -> list[str]:
    """FULL/PARTIAL/MISS of the centred block on each anchor, with the inward border shift."""
    g, p, lo = config.GRID, config.PATCH_SIZE, (window - 1) // 2
    rows = (top // p, (top + size - 1) // p)
    cols = (left // p, (left + size - 1) // p)
    br = (anchor // g - lo).clamp(0, g - window)
    bc = (anchor % g - lo).clamp(0, g - window)
    full = (br <= rows[0]) & (rows[1] < br + window) & (bc <= cols[0]) & (cols[1] < bc + window)
    part = (br <= rows[1]) & (rows[0] < br + window) & (bc <= cols[1]) & (cols[0] < bc + window)
    return [FULL if f else (PARTIAL if q else MISS) for f, q in zip(full.tolist(), part.tolist())]


@torch.no_grad()
def per_block(clf, adv, score, patch, top, left, size, window, bs=32):
    """{block: (rank list, coverage list)} for every image in adv."""
    out = {l: ([], []) for l in range(len(clf.blocks))}
    for i in range(0, len(adv), bs):
        with hooks.AttentionCapture(clf, store=("v",)) as cap:
            clf(adv[i:i + bs])
        for l in out:
            s = metrics.select_scores(cap.data[l].v, rule=score)               # (B, 196)
            top_patch = s[:, patch].max(1, keepdim=True).values
            out[l][0].extend((s[:, ~patch] < top_patch).float().mean(1).tolist())
            out[l][1].extend(coverage(s.argmax(1).cpu(), top, left, size, window))
    return out


def verdict(rank: list[float], cov: list[str]) -> dict:
    t = torch.tensor(rank)
    full = sum(c == FULL for c in cov) / max(len(cov), 1)
    return dict(n=len(cov), median_rank=float(t.median()) if len(t) else None,
                full=full, partial=sum(c == PARTIAL for c in cov) / max(len(cov), 1),
                both=bool(len(t) and t.median() >= RANK_BAR and full >= FULL_BAR))


def main():
    out_name, runs = sys.argv[1], sys.argv[2:]
    config.seed_everything()
    device = config.get_device()
    ds, _, class_indices = data.build_dataset()
    clf, _ = models.load_model(class_indices=class_indices, device=device)
    window = rsa.RSAConfig.for_patch(20, window_rule="centred", freeze_mask_after=0).window

    # Pool per (group, score, block): group is 'none' or 'capped'; capped keeps only
    # patches E1 counted as successes (meet the cap, clean-correct, misclassified).
    pool: dict = {}
    for run in runs:
        rec = json.loads((config.RESULTS_ROOT / f"{run}.json").read_text(encoding="utf-8"))
        patches = torch.load(config.RESULTS_ROOT / f"{run}_patches.pt", weights_only=True)
        st = rec["settings"]
        sub = (data.test_subset(ds) if st["image_set"] == "test"
               else data.dev_subset(ds, len(rec["index"])))
        assert list(sub.indices) == rec["index"], "image draw differs from the E1 run"
        x_all = torch.cat([x for x, _ in data.make_loader(sub)]).to(device)
        size = st["size"]
        for key, (pos, patch_px) in patches.items():
            loc, *rest = key.split("/")
            top, left = map(int, loc.split(","))
            if rest == ["none"]:
                keep, jobs = pos, [("none", s) for s in SCORES]
            elif rest[0] in SCORES and rest[1] == "1.0":
                won = set(rec["capped"][f"{loc}/{rest[0]}/1.0"]["by_weight"][rest[2]])
                sel = torch.tensor([int(p) in won for p in pos], dtype=torch.bool)
                keep, patch_px = pos[sel], patch_px[sel]
                jobs = [("capped", rest[0])]
            else:
                continue
            if not len(keep):
                continue
            adv = paste(x_all, keep, patch_px, top, left)
            mask = torch.zeros(config.N_IMAGE_TOKENS, dtype=torch.bool, device=device)
            mask[metrics.patch_token_indices(top, left, size, include_cls_offset=False)] = True
            for group, score in jobs:
                for l, (r, c) in per_block(clf, adv, score, mask, top, left, size, window).items():
                    acc = pool.setdefault(f"{group}/{score}", {}).setdefault(l, ([], []))
                    acc[0].extend(r)
                    acc[1].extend(c)
        print(f"{run}: done")

    table = {g: {l: verdict(*v) for l, v in sorted(blocks.items())} for g, blocks in pool.items()}
    for g, blocks in table.items():
        print(f"\n{g}")
        for l, v in blocks.items():
            print(f"  block {l:>2}  n {v['n']:>4}  median rank {v['median_rank']:.3f}  "
                  f"full {100 * v['full']:5.1f}%  partial {100 * v['partial']:5.1f}%"
                  f"{'   BOTH' if v['both'] else ''}")
    mech = {s: not any(v["both"] for v in table.get(f"capped/{s}", {}).values()) for s in SCORES}
    results.save(out_name, dict(purpose="E3: rank and coverage of the patch at every block",
                                runs=runs, rank_bar=RANK_BAR, full_bar=FULL_BAR, window=window,
                                blocks=table, mechanism_supported=mech),
                 n_eval_images=len(rec["index"]), attack_steps=st["steps"])


def self_check():
    g = config.GRID
    # Patch at (60,60), 20 px: token rows 3-4, cols 3-4. Anchor at (4,4) covers it fully.
    assert coverage(torch.tensor([4 * g + 4]), 60, 60, 20, 3) == [FULL]
    for top, left in ((60, 60), (100, 20), (0, 0), (204, 204), (20, 180)):
        full = torch.tensor([c == FULL for c in coverage(torch.arange(g * g), top, left, 20, 3)])
        assert torch.equal(full, metrics.centred_coverage(top, left, 20, 3)), (top, left)
    assert coverage(torch.tensor([2 * g + 2]), 60, 60, 20, 3) == [PARTIAL]
    assert coverage(torch.tensor([10 * g + 10]), 60, 60, 20, 3) == [MISS]
    assert coverage(torch.tensor([0]), 0, 0, 20, 3) == [FULL]       # border shift inward
    assert verdict([0.99, 0.97, 0.2], [FULL, FULL, MISS])["both"]
    assert not verdict([0.99, 0.5, 0.2], [FULL, FULL, FULL])["both"]


if __name__ == "__main__":
    self_check()
    main()
