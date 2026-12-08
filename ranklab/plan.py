from itertools import product

DOMAINS = ("TaobaoAd_x1","KuaiVideo_x1")
BASES = ("DCNv2-DIN","RankMixer","OneTrans","HyFormer","RankElastor")
MODES = ("no-spectrum","no-fullmix","no-glu","no-mm-cross")
SEEDS = (2026,2024,2025)
SCALES = {"small":(24,2),"base":(32,4),"large":(40,6)}
VERSION = "spectral-v1"


def recipe(domain,model,scale="base",seed=2026,variant="full",family="baseline"):
    width,depth = SCALES[scale]
    return dict(name=f"{domain}-{model}-{scale}-{seed}-{variant}",domain=domain,model=model,scale=scale,
                width=width,depth=depth,seed=seed,variant=variant,family=family,version=VERSION,
                lr=0.001,alpha=0.0005,gamma=0.5,max_epochs=12,patience=2,global_batch=8192)


def jobs(winners=None):
    out = [recipe(d,m) for d,m in product(DOMAINS,BASES)]
    out += [recipe(d,"Spectral",family="enhanced") for d in DOMAINS]
    out += [recipe(DOMAINS[1],"Spectral",variant=v,family="ablation") for v in MODES]
    out += [recipe(DOMAINS[0],m,scale=w,family="scaling") for m,w in product(("RankMixer","OneTrans","Spectral"),("small","large"))]
    if winners:
        out += [recipe(d,m,seed=s,family="paired") for d in DOMAINS for s in SEEDS[1:] for m in (winners[d],"Spectral")]
    return out
