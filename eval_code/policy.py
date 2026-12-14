"""Fit score cutoffs on validation only. Costs use PaySim source units."""
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


@dataclass(frozen=True)
class Costs:
    false_block: float
    review: float
    loss_rate: float = 0.5
    detection: float = 0.90
    capacity: float = 0.01
    max_block_fpr: float = 0.005


def curve(y, score, amount):
    """Descending score prefixes including the option of flagging nobody."""
    y, score, amount = (np.asarray(a, dtype=float) for a in (y, score, amount))
    if not (np.isin(y, [0, 1]).all() and 0 < y.sum() < len(y)
            and np.isfinite(amount).all() and (amount >= 0).all()
            and ((score >= 0) & (score <= 1)).all()):
        raise ValueError("Expected both binary classes, nonnegative amounts and scores in [0,1]")
    order = np.argsort(-score, kind="stable")
    s = score[order]
    k = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    tp = np.r_[0, y[order].cumsum()][k].astype(int)
    caught = np.r_[0, (y * amount)[order].cumsum()][k]
    return pd.DataFrame(dict(threshold=np.r_[np.nextafter(1., 2.), s[k[1:] - 1]],
                             k=k, tp=tp, fp=k-tp, fn=tp[-1]-tp,
                             tn=len(y)-tp[-1]-k+tp, caught=caught,
                             precision=tp/np.maximum(k, 1), recall=tp/tp[-1],
                             f1=2*tp/(k+tp[-1])))


def choose(table, costs):
    """Top b blocked, next r-b reviewed. Optimize over tied score groups in O(n)."""
    k = table.k.to_numpy()
    loss = table.caught.to_numpy() * costs.loss_rate
    fp = table.fp.to_numpy()
    # Relative costs of applying each action to a whole prefix vs approving all.
    block = costs.false_block * fp - loss
    review = costs.review * k - costs.detection * loss
    delta = block - review
    candidates = deque()
    best = (0., 0, 0)
    for r, count in enumerate(k):
        if fp[r] <= costs.max_block_fpr * fp[-1]:
            while candidates and delta[candidates[-1]] > delta[r]:
                candidates.pop()
            candidates.append(r)
        while candidates and count - k[candidates[0]] > costs.capacity * k[-1]:
            candidates.popleft()
        if not candidates:
            break
        b = candidates[0]
        best = min(best, (review[r] + delta[b], r, b))
    _, r, b = best
    return dict(review=float(table.threshold.iloc[r]), block=float(table.threshold.iloc[b]))


def evaluate(y, score, amount, thresholds, costs):
    """Report alert metrics before review and expected cost after review."""
    y, score, amount = map(np.asarray, (y, score, amount))
    fraud = y == 1
    alert = score >= thresholds["review"]
    blocked = score >= thresholds["block"]
    review = alert & ~blocked
    tp, fp = int(np.count_nonzero(alert & fraud)), int(np.count_nonzero(alert & ~fraud))
    fn, tn = int(fraud.sum()-tp), int((~fraud).sum()-fp)
    loss = amount * fraud * costs.loss_rate
    saved = loss[blocked].sum() + costs.detection * loss[review].sum()
    false_blocks = int((blocked & ~fraud).sum())
    net = saved - false_blocks * costs.false_block - review.sum() * costs.review
    return dict(ap=average_precision_score(y, score), roc_auc=roc_auc_score(y, score),
                brier=brier_score_loss(y, score), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/max(tp+fp, 1), recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),
                reviews=int(review.sum()), review_rate=review.mean(), blocks=int(blocked.sum()),
                false_blocks=false_blocks, block_fpr=false_blocks/(fp+tn),
                amount_recall=loss[alert].sum()/loss.sum() if loss.sum() else 0.,
                cost=loss.sum()-net, net_savings=net)


def capacity_table(table):
    """Never split ties to fill the queue. Report actual depth and lift."""
    rows = []
    for target in (.001, .005, .01, .02, .05, .1):
        i = table.k.searchsorted(target * table.k.iloc[-1], side="right") - 1
        row = table.iloc[i]
        depth = row.k / table.k.iloc[-1]
        rows.append(dict(target=target, depth=depth, precision=row.precision, gain=row.recall,
                         lift=row.recall/depth if depth else 0.,
                         amount_gain=row.caught/max(table.caught.iloc[-1], 1e-12)))
    return pd.DataFrame(rows)
