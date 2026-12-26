"""Split the IEMOCAP Session-5 context gain (k=8 minus k=0) by scripted vs improvised dialogues.
Usage: python scripted_vs_improvised.py <dir with pooled .npz> <meta_iemocap.csv>"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from scipy import stats
D, META = sys.argv[1], sys.argv[2]
m = pd.read_csv(META); wf = lambda a, b: 100 * f1_score(a, b, average='weighted')
rows = []
for name, e0, e8 in [('full', 'T2_fixed0', 'T2_fixed8'), ('text-only', 'ATTR_text_k0', 'ATTR_text_k8')]:
    z0 = np.load(f'{D}/{e0}_iemocap_pooled.npz'); z8 = np.load(f'{D}/{e8}_iemocap_pooled.npz')
    te = z0['te']; n = len(np.unique(te)); S = len(z0['y']) // n
    O = te.min() - int((m.split == 'test').values.argmax()); sub = m.iloc[te[:n] - O]; assert (sub.split == 'test').all()
    scripted = sub.dialogue_id.str.contains('script').values
    G = {}
    for nm, msk in [('scripted', scripted), ('improvised', ~scripted)]:
        g = []
        for s in range(S):
            sl = slice(s * n, (s + 1) * n); y, p0, p8 = z0['y'][sl], z0['p'][sl], z8['p'][sl]
            g.append((wf(y[msk], p0[msk]), wf(y[msk], p8[msk])))
        g = np.array(g); d = g[:, 1] - g[:, 0]; t = stats.t.ppf(.975, S - 1) * d.std(ddof=1) / S ** .5
        rows.append(dict(model=name, subset=nm, n=int(msk.sum()), k0=g[:, 0].mean(), k8=g[:, 1].mean(), gain=d.mean(), sd=d.std(ddof=1), ci_lo=d.mean() - t, ci_hi=d.mean() + t)); G[nm] = d
    dd = G['scripted'] - G['improvised']; t = stats.t.ppf(.975, S - 1) * dd.std(ddof=1) / S ** .5
    rows.append(dict(model=name, subset='scripted-improvised', n=n, gain=dd.mean(), sd=dd.std(ddof=1), ci_lo=dd.mean() - t, ci_hi=dd.mean() + t, p=stats.ttest_rel(G['scripted'], G['improvised']).pvalue))
df = pd.DataFrame(rows); print(df.round(2).to_string(index=False)); df.to_csv(f'{D}/scripted_vs_improvised.csv', index=False)
