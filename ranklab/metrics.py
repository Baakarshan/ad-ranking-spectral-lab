"""Exact AUC/logloss and observation-weighted within-user AUC, handling ties."""
import numpy as np
from sklearn.metrics import roc_auc_score


def one_task(y, p, users, sort_by_user=None, *, from_logits=False):
    if not len(y):
        return dict(auc=None,gauc=None,logloss=None,gauc_rows=0,gauc_users=0,rows=0)
    if not np.all(np.isfinite(p)):
        raise ValueError("nonfinite prediction")
    auc = float(roc_auc_score(y,p)) if 0 < y.sum() < len(y) else None
    if from_logits:
        signed=np.where(y,-p,p).astype(np.float64)
        logloss=float(np.logaddexp(0.,signed).mean())
    else:
        if not np.all((p>=0)&(p<=1)):raise ValueError("invalid predicted probability")
        safe = np.clip(p.astype(np.float64),1e-15,1-1e-15)
        logloss = -float(np.mean(np.where(y,np.log(safe),np.log1p(-safe))))
    if sort_by_user is not None:
        y,p,users=y[sort_by_user],p[sort_by_user],users[sort_by_user]
    ix=np.lexsort((p,users))
    y,p,users = y[ix],p[ix],users[ix]
    user_change=users[1:]!=users[:-1]
    starts=np.r_[0,np.flatnonzero(user_change)+1]
    tie_starts=np.r_[0,np.flatnonzero(user_change | (p[1:]!=p[:-1]))+1]
    tie_ends=np.r_[tie_starts[1:],len(y)]
    # Average one-based ranks for equal scores, then translate to ranks within each user.
    ranks=np.repeat((tie_starts+1+tie_ends)*.5,tie_ends-tie_starts)
    counts=np.diff(np.r_[starts,len(y)])
    positive=np.add.reduceat(y.astype(np.int64),starts)
    negative=counts-positive
    rank_sums=np.add.reduceat(ranks*y,starts)-starts*positive
    eligible=(positive>0)&(negative>0)
    numerator=rank_sums-positive*(positive+1)*.5
    weighted=np.sum(counts[eligible]*numerator[eligible]/(positive[eligible]*negative[eligible]))
    coverage=counts[eligible].sum()
    groups=eligible.sum()
    return {"auc":auc,"gauc":float(weighted/coverage) if coverage else None,"logloss":logloss,
            "gauc_rows":int(coverage),"gauc_users":groups,"rows":len(y)}
