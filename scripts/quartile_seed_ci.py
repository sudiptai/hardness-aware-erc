"""Seed-level confidence intervals and trend statistics for the hardness-quartile context gain (Table V).
Reads the pooled test predictions (<exp>_<corpus>_pooled.npz: y, p, h, te; rows = 5 seeds x test set, seed-major)."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else '.'
wf = lambda y, p: 100 * f1_score(y, p, average='weighted')
rows = []
for corpus in ['iemocap', 'meld', 'emorynlp']:
    a = np.load(f'{D}/T2_fixed0_{corpus}_pooled.npz'); b = np.load(f'{D}/T2_fixed8_{corpus}_pooled.npz')
    n = len(np.unique(a['te'])); S = len(a['y']) // n; assert (a['te'] == b['te']).all()
    h = a['h'][:n]; r = stats.rankdata(h, method='ordinal'); q = np.minimum(((r - 1) * 4) // n, 3).astype(int)
    G = np.zeros((S, 4))
    for s in range(S):
        sl = slice(s * n, (s + 1) * n); y, p0, p8 = a['y'][sl], a['p'][sl], b['p'][sl]
        for j in range(4): m = q == j; G[s, j] = wf(y[m], p8[m]) - wf(y[m], p0[m])
    tcrit = stats.t.ppf(.975, S - 1)
    for j in range(4):
        g = G[:, j]; rows.append(dict(corpus=corpus, Q=j + 1, gain_mean=g.mean(), gain_sd=g.std(ddof=1), ci_lo=g.mean() - tcrit * g.std(ddof=1) / S ** .5, ci_hi=g.mean() + tcrit * g.std(ddof=1) / S ** .5))
    slope = np.array([np.polyfit(np.arange(4), G[s], 1)[0] for s in range(S)]); d41 = G[:, 3] - G[:, 0]
    for name, v in [('slope', slope), ('Q4-Q1', d41)]:
        rows.append(dict(corpus=corpus, Q=name, gain_mean=v.mean(), gain_sd=v.std(ddof=1), ci_lo=v.mean() - tcrit * v.std(ddof=1) / S ** .5, ci_hi=v.mean() + tcrit * v.std(ddof=1) / S ** .5, p=stats.ttest_1samp(v, 0).pvalue))
df = pd.DataFrame(rows); print(df.round(3).to_string(index=False)); df.to_csv(f'{D}/table_V_seed_level.csv', index=False)
