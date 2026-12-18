"""Fig. 2 detection architectures, single-column vertical layout (3.5 in)."""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Polygon
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6})
W, H = 3.5, 4.3
fig = plt.figure(figsize=(W, H)); A = fig.add_axes([0, 0, 1, 1])
XM, YM = 100, 100 * H / W; A.set_xlim(0, XM); A.set_ylim(0, YM); A.axis('off')
BL = '#1f5a96'; DK = '#14365c'; RD = '#d62728'; LB = '#9fbbd9'; NAV = '#1b2a41'
def T(x, y, s, **k):
    k.setdefault('ha', 'center'); k.setdefault('va', 'center'); k.setdefault('color', NAV); A.text(x, y, s, **k)
def arr(a, b): A.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=.9, color=NAV, shrinkA=0, shrinkB=0))

# input
rng = np.random.default_rng(1); t = np.linspace(0, 1, 600)
on = ((((t * 5.5) % 1) >= .5) & (t < .9)).astype(float)
sm = np.convolve(on, np.ones(30) / 30, 'same')
A.plot(30 + 64 * t, 108 + 9 * sm + .6 * rng.standard_normal(600) * (.3 + sm), color=BL, lw=.5)
T(15, 113, 'Normalised\nenvelope $z$', fontsize=6.3, fontweight='bold')
arr((30, 105), (22, 98)); arr((70, 105), (78, 98))

# (a) MLP, left half
T(25, 96, '(a) MLP', fontsize=7, fontweight='bold')
cols = [(6, 6, '18'), (17, 7, '32'), (28, 5, '16'), (38, 1, '1')]; yc = 77
pts = [[(x, yc + (i - (n - 1) / 2) * 3.2) for i in range(n)] for x, n, _ in cols]
for L in range(3):
    for p in pts[L]:
        for q in pts[L + 1]: A.plot(*zip(p, q), color='#b5b5b5', lw=.25, zorder=1)
for L, (P, (x, n, lab)) in enumerate(zip(pts, cols)):
    for p in P: A.add_patch(Circle(p, 1.15, fc=RD if L == 3 else BL, ec=DK, lw=.4, zorder=2))
    if n > 1: T(x, yc + (n + 1) / 2 * 3.2 - .3, '⋮', fontsize=6)
    T(x, 62.5, lab, fontsize=6)

# (b) TCN, right half
T(75, 96, '(b) TCN', fontsize=7, fontweight='bold')
xs = [55 + i * 2.85 for i in range(15)]
rows = [(88, 'in'), (81, '1'), (74, '2'), (67, '4'), (60, '8')]
o = 12
span = {4: (o, o)}
for r in range(4, 0, -1):
    d = 2 ** (r - 1); a, b = span[r]; span[r - 1] = (a - d, b + d)
left = [(xs[max(span[r][0], 0)] - 1.3, rows[r][0]) for r in range(5)]
right = [(xs[min(span[r][1], 14)] + 1.3, rows[r][0]) for r in range(5)][::-1]
A.add_patch(Polygon(left + right, closed=True, fc=RD, alpha=.12, ec='none', zorder=0))
for r, (y, lab) in enumerate(rows):
    A.text(53, y, lab if r == 0 else 'd=' + lab, ha='right', va='center', fontsize=5.3, color=NAV)
    for x in xs: A.add_patch(Circle((x, y), .85, fc=LB if r == 0 else BL, ec=DK, lw=.3, zorder=2))
def tree(r, i):
    if r == 0: return
    for k in (-1, 0, 1):
        j = i + k * 2 ** (r - 1)
        if 0 <= j < len(xs):
            A.plot([xs[i], xs[j]], [rows[r][0], rows[r - 1][0]], color=RD, lw=.5, zorder=1); tree(r - 1, j)
tree(4, o)
A.add_patch(Circle((xs[o], rows[4][0]), 1.2, fc=RD, ec=DK, lw=.4, zorder=3))
T(75, 55, 'receptive field', fontsize=5.5, color=RD)

# outputs
arr((38, 59), (38, 48)); arr((xs[o], 57.5), (70, 48))
T(50, 45, 'per-frame probability', fontsize=6.3, fontweight='bold')
k = np.exp(-np.linspace(-3, 3, 61) ** 2); k /= k.sum()
p = np.clip(np.convolve(np.convolve(on, k, 'same'), k, 'same'), 0, 1)
X = 14 + 80 * t
A.plot([12, 12], [24, 40], color=NAV, lw=.6); A.plot([12, 95], [24, 24], color=NAV, lw=.6)
for v in (0, .5, 1): A.text(10.5, 24 + 16 * v, f'{v:.1f}', ha='right', va='center', fontsize=5.3, color=NAV)
A.plot([12, 95], [32, 32], ls='--', color=NAV, lw=.5)
A.plot(X, 24 + 16 * p, color=RD, lw=.9)
arr((50, 21.5), (50, 17))
T(50, 14.5, 'detected segments', fontsize=6.3, fontweight='bold')
A.fill_between(X, 2, 11, where=on > 0, step='mid', color=BL, lw=0)
fig.savefig('fig_nn.pdf'); fig.savefig('fig_nn.png', dpi=300)
