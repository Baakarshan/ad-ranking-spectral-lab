"""Exact AUC/logloss and observation-weighted within-user AUC, handling ties."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def one_task(y, p, users, sort_by_user=None):
    if not np.all(np.isfinite(p)) or not np.all((p>=0)&(p<=1)):
        raise ValueError("invalid predicted probability")
    auc = float(roc_auc_score(y,p)) if 0 < y.sum() < len(y) else None
    safe = np.clip(p.astype(np.float64),1e-15,1-1e-15)
    logloss = -float(np.mean(np.where(y,np.log(safe),np.log1p(-safe))))
    del safe
    ix = np.argsort(users,kind="stable") if sort_by_user is None else sort_by_user
    y,p,users = y[ix],p[ix],users[ix]
    ends = np.r_[0,np.flatnonzero(users[1:]!=users[:-1])+1,len(y)]
    weighted = coverage = groups = 0
    for start,end in zip(ends[:-1],ends[1:]):
        target = y[start:end].astype(bool)
        pos = int(np.count_nonzero(target))
        neg = len(target)-pos
        if pos and neg:
            rank_sum = rankdata(p[start:end])[target].sum()
            weighted += len(target)*(rank_sum-pos*(pos+1)/2)/(pos*neg)
            coverage += len(target)
            groups += 1
    return {"auc":auc,"gauc":float(weighted/coverage) if coverage else None,"logloss":logloss,
            "gauc_rows":int(coverage),"gauc_users":groups,"rows":len(y)}
