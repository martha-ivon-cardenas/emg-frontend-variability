"""Fig. 1 overview, single-column 2x2 layout (3.5 in wide)."""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch
from scipy.signal import butter, sosfiltfilt, sosfreqz
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6, 'axes.linewidth': .5})
rng = np.random.default_rng(3)
BLUE = '#2F5F98'; ORG = '#D9772B'; GRN = '#3C9A5F'; PUR = '#7A4EA3'; GRY = '#555555'
W, H = 3.5, 4.0
fig = plt.figure(figsize=(W, H)); A = fig.add_axes([0, 0, 1, 1])
XM, YM = 100, 100 * H / W; A.set_xlim(0, XM); A.set_ylim(0, YM); A.axis('off')
def ax_at(x, y, w, h): return fig.add_axes([x / XM, y / YM, w / XM, h / YM])
def T(x, y, s, **k):
    k.setdefault('ha', 'center'); k.setdefault('va', 'center'); A.text(x, y, s, **k)
def arrow(a, b, c=GRY, lw=1):
    A.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=lw, color=c, shrinkA=0, shrinkB=0))
def panel(x, y, w, h, c, t):
    A.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2', fc=c, ec='none'))
    A.text(x + 2, y + h - 3.5, t, fontweight='bold', fontsize=6.8, va='center')
# panels: top row y 58-113, bottom row y 1-56
panel(1, 59, 48.5, 54, '#FBE3E3', '(a) Acquisition')
panel(50.5, 59, 48.5, 54, '#E3ECFA', '(b) Heterogeneous devices')
panel(1, 1, 48.5, 56, '#FDF5D6', '(c) Simulation and learning')
panel(50.5, 1, 48.5, 56, '#EFE6F6', '(d) Outputs and evaluation')

# ---- (a) silhouette + devices
sk = '#CFD6DE'; cx = 12
def limb(p, q, w=5): A.plot([p[0], q[0]], [p[1], q[1]], color=sk, lw=w, solid_capstyle='round', zorder=2)
A.add_patch(Circle((cx, 101), 2.8, fc=sk, ec='none', zorder=2))
A.add_patch(Polygon([[cx - 4, 96.5], [cx + 4, 96.5], [cx + 3.2, 83], [cx - 3.2, 83]], fc=sk, ec='none', zorder=2))
limb((cx - 4.3, 95.5), (cx - 5.8, 88)); limb((cx - 5.8, 88), (cx - 6.6, 81), 4)
limb((cx + 4.3, 95.5), (cx + 5.8, 88)); limb((cx + 5.8, 88), (cx + 6.6, 81), 4)
limb((cx - 1.8, 83), (cx - 2.1, 74), 6); limb((cx - 2.1, 74), (cx - 2.3, 66), 5)
limb((cx + 1.8, 83), (cx + 2.1, 74), 6); limb((cx + 2.1, 74), (cx + 2.3, 66), 5)
mus = [((cx, 97.8), '#D664A6'), ((cx + 6.2, 84.5), PUR), ((cx - 2, 78), '#C44E52'), ((cx + 2.1, 76), '#8C6D46')]
for p, c in mus: A.add_patch(Circle(p, 1.2, fc=c, ec='w', lw=.5, zorder=4))
for i, l in enumerate(['Cervical', 'Forearm', 'Quadriceps', 'Hamstrings']):
    A.add_patch(Circle((24, 77 - i * 3.7), 1, fc=mus[i][1], ec='w', lw=.4))
    A.text(26, 77 - i * 3.7, l, va='center', fontsize=5.3)
def dev(y, col, t, s):
    A.add_patch(FancyBboxPatch((25, y), 22, 9, boxstyle='round,pad=0,rounding_size=1.2', fc='w', ec=col, lw=.9))
    T(36, y + 6, t, fontweight='bold', color=col, fontsize=5.8); T(36, y + 2.6, s, fontsize=5, color=GRY)
dev(95, BLUE, 'BIOPAC', 'reference, 1st'); dev(81, ORG, 'Prototype', '2nd, after 10 min')
arrow((cx + 4, 94), (25, 98), BLUE); arrow((cx + 4, 88), (25, 85), ORG)
T(25, 61.5, '17 healthy volunteers', fontsize=5.3, color=GRY)

# ---- (b) signals
t = np.linspace(0, 50, 5000)
env = sum(1 / (1 + np.exp(-(t - 10 * k) * 4)) - 1 / (1 + np.exp(-(t - 10 * k - 5) * 4)) for k in range(5))
def emg(o, amp, noise, off):
    x = sosfiltfilt(butter(o, [0.05, 0.45], btype='band', output='sos'), rng.standard_normal(t.size) * (0.08 + env * amp))
    return x + noise * rng.standard_normal(t.size) + off
sig = [(emg(4, 1, .01, 0), BLUE, 'BIOPAC'), (emg(6, .8, .05, 0), ORG, '$P_1$: order 12'),
       (emg(8, .6, .04, 0), ORG, '$P_2$: DC offset'), (emg(2, .9, .09, 0), ORG, '$P_n$: noise floor')]
for i, (x, c, l) in enumerate(sig):
    ax = ax_at(54, 96 - i * 10.5, 42, 6.5); ax.plot(t, x, lw=.2, color=c); ax.axis('off'); ax.set_xlim(0, 50)
    for k in range(5): ax.axvspan(10 * k, 10 * k + 5, color=GRN, alpha=.10, lw=0)
    ax.text(0, 1.02, l, transform=ax.transAxes, fontsize=5.2, color=c, va='bottom')
T(75, 62, '5 × (5 s contraction / 5 s rest)', fontsize=5.2, color=GRY)

# ---- (c) simulator + detectors
A.add_patch(FancyBboxPatch((4, 30), 42, 20, boxstyle='round,pad=0,rounding_size=1.5', fc='w', ec=GRN, lw=.8))
T(15, 46.5, 'Front-end\nsimulator', fontsize=5.8, fontweight='bold', color=GRN)
fx = ax_at(27, 34, 17, 13)
for o, a in [(2, .4), (4, .6), (6, .8), (8, 1)]:
    w, h = sosfreqz(butter(o, [0.02, 0.4], btype='band', output='sos'), 512)
    fx.plot(w / np.pi, 20 * np.log10(abs(h) + 1e-6), color=GRN, alpha=a, lw=.6)
fx.set_ylim(-60, 5); fx.set_xticks([]); fx.set_yticks([])
for s in fx.spines.values(): s.set_color('#999')
T(15, 36, 'order, $f_c$, bits,\nnoise, offset,\ncompression', fontsize=4.8, color=GRY)
A.add_patch(FancyBboxPatch((4, 18), 42, 8.5, boxstyle='round,pad=0,rounding_size=1.2', fc='w', ec=GRY, lw=.6))
T(25, 22.3, '1 calibrated parameter per device\n(leave-one-subject-out)', fontsize=5)
A.add_patch(FancyBboxPatch((4, 4), 42, 10, boxstyle='round,pad=0,rounding_size=1.2', fc='w', ec=GRN, lw=.8))
T(25, 9, 'Detectors (Fig. 2): threshold,\n6 classical learners, TCN', fontsize=5)
arrow((25, 30), (25, 26.6)); arrow((25, 18), (25, 14.1))

# ---- (d) outputs
ox = ax_at(54, 37, 42, 9)
x = sig[2][0]; e = np.convolve(np.abs(x), np.ones(80) / 80, 'same')
ox.plot(t, x, lw=.15, color='#BBB'); ox.plot(t, e * 2.2, color=PUR, lw=.7)
for k in range(5): ox.axvspan(10 * k + .3, 10 * k + 5.2, color=PUR, alpha=.12, lw=0)
ox.axis('off'); ox.set_xlim(0, 50)
T(75, 49, 'Contraction / rest segmentation', fontsize=5.5, fontweight='bold', color=PUR)
T(75, 31, 'Device error taxonomy', fontsize=5.5, fontweight='bold', color=PUR)
T(75, 25.5, 'contrast loss · scale bias · DC offset\ncontrast ceiling · polarity', fontsize=4.8, color=GRY)
A.add_patch(FancyBboxPatch((54, 4), 42, 12, boxstyle='round,pad=0,rounding_size=1.2', fc='w', ec=PUR, lw=.7))
T(75, 12, 'Leave-one-device-out + stress test', fontsize=4.9, fontweight='bold')
T(75, 7.3, 'count error, F1 → design guidelines', fontsize=4.9, color=GRY)

# flow arrows between panels
arrow((48.5, 86), (52, 86)); arrow((75, 59.5), (40, 55.5)); arrow((48.5, 28), (52, 28))
fig.savefig('fig_overview.pdf'); fig.savefig('fig_overview.png', dpi=300)
