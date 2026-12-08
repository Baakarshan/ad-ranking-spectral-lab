"""The locked nineteen-run A/B/C/D ranking protocol."""
from itertools import product

DOMAINS = ("TaobaoAd_x1", "KuaiVideo_x1")
TAOBAO, KUAI = DOMAINS
BASES = ("DCNv2-DIN", "RankMixer", "OneTrans", "RankElastor")
MODES = ("no-mm-cross", "no-spectrum", "no-fullmix-glu", "legacy-joint")
SEEDS = (2026, 2024, 2025)
SCALES = {"small": (128, 2), "base": (256, 3), "large": (384, 6)}
VERSION = "spectral-bidirectional-slotffn-v4"
TOTAL = 19
PHASE_ENDS = (5, 9, 15, 19)


def recipe(domain, model, scale="base", seed=2026, variant="full", family="A"):
    width, depth = SCALES[scale]
    return dict(name=f"{VERSION}-{domain}-{model}-{scale}-{seed}-{variant}",
                domain=domain, model=model, scale=scale, width=width, depth=depth,
                seed=seed, variant=variant, family=family, version=VERSION,
                lr=0.001, alpha=0.0005, gamma=0.5, max_epochs=12, patience=2,
                global_batch=8192)


def jobs(winners=None):
    experiments = [recipe(TAOBAO,m) for m in (*BASES,"Spectral")]
    experiments += [recipe(TAOBAO,m,scale=s,family="B") for m,s in product(("OneTrans","Spectral"),("small","large"))]
    experiments += [recipe(KUAI,m,family="C") for m in ("RankElastor","Spectral")]
    experiments += [recipe(KUAI,"Spectral",family="C",variant=v) for v in MODES]
    if winners:
        winner = winners[TAOBAO]
        if winner not in BASES:
            raise ValueError("D must use an A-stage baseline selected on Taobao validation")
        experiments += [recipe(TAOBAO,m,seed=s,family="D") for s,m in product(SEEDS[1:],(winner,"Spectral"))]
    return experiments
