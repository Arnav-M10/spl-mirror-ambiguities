"""make_final_figures.py -- final Figs. 1-3 for the IEEE SPL Letter "Mirror Ambiguities in Blind Gain-Phase
Array Calibration".

Canvas sizes are exact (no bbox cropping):
  spl_letter_figA.pdf/.png  3.50 x 2.20 in  (Fig. 1, geometry; single column)
  spl_letter_figB.pdf/.png  3.50 x 2.40 in  (Fig. 2, RMSE vs N; single column)
  spl_letter_figC.pdf/.png  3.50 x 2.40 in  (Fig. 3, dispersion; single column, 2 panels)
Revision (30 Nov 2026, audit item S16 / compliance item 4): Fig. 1(b) dual-lattice shift relabelled ell -> kappa
(kappa = (2k, 0) in Lambda*), panel letters (a), (b) on one baseline at the panels' top-left; Fig. 3 'exact mirror'
label moved clear of the y-axis break glyph and the two upper legends merged into one 2-row block.
Serif text (Times New Roman, mathtext STIX), every text element >= 8 pt (checked), Okabe-Ito colours with one
meaning per colour across all figures, vector PDF (TrueType embedded) + 300-dpi PNG.

Colour key (shared by all figures)
  black        true arrivals (Fig. 1); calibrated estimator/CRB (Fig. 2); shift arrows
  vermilion    false (mirror) arrivals (Fig. 1 only)
  grey         neutral geometry / out-of-range shell mirror / reference lines
  green, sky, reddish purple   source-elevation offset a = 10, 3, 0 deg (Fig. 2 only)
  orange, blue                 clock-delay / delay + constant-phase sensor model (Fig. 3 only)

Inputs (read from the current directory, or from FIGDATA=<dir> holding files of the same base names):
  rmse_summary.csv, dispersion_exact.csv, dispersion_finiteN_summary_with_prediction.csv,
  ramamohan_lattice_followup.py and ramamohan_setting_check.py (imported for the exact lattice example).
Outputs (current directory): the six figure files and figure_qa_final.txt.
"""
import os, sys, shutil, itertools
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Circle, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

SRC = {}   # inputs are read from the current directory (or FIGDATA=<dir>)
def inp(name):
    d = os.environ.get('FIGDATA')
    if d and os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
    if os.path.exists(name): return name
    raise FileNotFoundError(name)
for mod in ['ramamohan_setting_check.py', 'ramamohan_lattice_followup.py']:   # importable under their own names
    if not os.path.exists(mod): shutil.copy(inp(mod), mod)
sys.path.insert(0, os.getcwd())
import ramamohan_setting_check as m
import ramamohan_lattice_followup as lat

# ------------------------------------------------------------------ style
try:
    apply_figure_style(font='Times New Roman', sizes=(9, 8, 8))   # noqa: F821 (only inside the analysis kernel)
except NameError:
    pass
mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'legend.title_fontsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 300,
    'lines.linewidth': 1.0, 'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.titlesize': 9})
OI = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', blue='#0072B2',
          verm='#D55E00', purple='#CC79A7')
GREY, LGREY, DGREY = '#8c8c8c', '#d9d9d9', '#555555'
TRUE_C, MIR_C = OI['black'], OI['verm']
TW = 2 * np.pi
QA = []

def letter(fig, xy, s):
    fig.text(xy[0], xy[1], s, fontsize=9, fontweight='bold', ha='left', va='top')

def arrow(ax, a, b, color='k', lw=0.85, z=5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=6.5, lw=lw, color=color,
                                 shrinkA=2.8, shrinkB=2.8, zorder=z))

# ------------------------------------------------------------------ QA
def qa(fig, name, marker_check_axes):
    """size, font floor, canvas containment, text-text overlap, and text/legend boxes covering data markers."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); fb = fig.bbox
    hidden = set()
    for ax in fig.axes:
        for axis, lim in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo * (1 - 1e-9) <= tk.get_loc() <= hi * (1 + 1e-9)) or not tk.label1.get_visible():
                    hidden.update([tk.label1, tk.label2])
    T = [t for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible() and t not in hidden]
    small = [(t.get_text(), t.get_fontsize()) for t in T if t.get_fontsize() < 8 - 1e-9]
    bb = [(t, t.get_window_extent(r)) for t in T]
    outside = [t.get_text() for t, B in bb if B.x0 < fb.x0 - 0.5 or B.x1 > fb.x1 + 0.5 or B.y0 < fb.y0 - 0.5 or B.y1 > fb.y1 + 0.5]
    tick = {t for ax in fig.axes for t in ax.get_xticklabels() + ax.get_yticklabels()}
    ov = [(a.get_text(), b.get_text()) for i, (a, A) in enumerate(bb) for b, B in bb[i + 1:]
          if A.overlaps(B) and not (a in tick and b in tick and a.axes is not b.axes)]
    # data markers (display coords) of every non-legend Line2D in the checked axes
    pts = []
    for ax in marker_check_axes:
        for ln in ax.get_lines():
            if ln.get_marker() in (None, 'None', '', ' ') or ln.get_label().startswith('legend'): continue
            xy = ln.get_transform().transform(np.c_[ln.get_xdata(orig=False), ln.get_ydata(orig=False)])
            rad = ln.get_markersize() / 72 * fig.dpi / 2
            pts += [(p, rad) for p in xy if np.all(np.isfinite(p))]
    boxes = [(t.get_text(), B) for t, B in bb if t not in tick]
    for lg in [a.get_legend() for a in fig.axes if a.get_legend()] + list(fig.legends):
        boxes.append(('<legend>', lg.get_window_extent(r)))
    cover = sorted({nm for nm, B in boxes for p, rad in pts
                    if B.x0 - rad < p[0] < B.x1 + rad and B.y0 - rad < p[1] < B.y1 + rad})
    w, h = fig.get_size_inches()
    QA.append(f'{name}: canvas {w:.2f} x {h:.2f} in; text items {len(T)}; min font {min(t.get_fontsize() for t in T):.1f} pt; '
              f'fonts < 8 pt: {small or "none"}; text outside canvas: {outside or "none"}; '
              f'text-text overlaps: {ov or "none"}; text/legend boxes covering a data marker: {cover or "none"}')

def save(fig, name, marker_axes):
    qa(fig, name, marker_axes)
    fig.savefig(f'{name}.pdf'); fig.savefig(f'{name}.png', dpi=300); plt.close(fig)

# ================================================================== Fig. 1: reflection + lattice aliasing
# ---- exact lattice-aliased example (L-shaped lambda/2 array, M = 7), computed with the follow-up script
P_L, Bas = lat.lshape(0.5); Gs = lat.recip(Bas)
th_true = np.radians([43.0, 105.0]); U = m.u(th_true)
alts = []
for delta, G, up1, up2 in lat.aliased_alternatives(U[:, 0], U[:, 1], Gs):
    if np.linalg.norm(G) < 1e-9: continue                                    # G = 0 is the shell mirror itself
    thp = np.mod(np.arctan2([up1[1], up2[1]], [up1[0], up2[0]]), TW)
    if np.all(thp <= np.pi + 1e-12) and m.circ_set_dist(thp, th_true) > np.deg2rad(0.5):
        alts.append((delta, G, thp))
assert len(alts) == 1, alts
delta, G, thp = alts[0]
rng = np.random.default_rng(2026); Mx = P_L.shape[0]; errs = []
for _ in range(1000):                                   # gain/power/noise draws as in the follow-up script
    g = rng.uniform(0.5, 2, Mx) * np.exp(1j * rng.uniform(-np.pi, np.pi, Mx)); g[0] = 1
    ss = rng.uniform(0.5, 2, 2); sn = np.full(Mx, 0.1)
    R = m.cov(P_L, g, th_true, ss, sn); Rp = m.cov(P_L, g * np.exp(-1j * TW * (P_L @ delta)), thp, ss, sn)
    errs.append(np.linalg.norm(Rp - R) / np.linalg.norm(R))
misfit = max(errs); assert misfit < 1e-12, misfit
gsh, thsh, _ = m.mirror_2src(P_L, g, th_true, ss)
QA.append(f'Fig.1(b) lattice example: L-shaped M={Mx}, d=lambda/2, positions (lambda) {P_L.tolist()}; '
          f'|reciprocal vector|min/k = {min(np.linalg.norm(x) for x in Gs):.3f}; truth theta = {np.degrees(th_true).tolist()} deg; '
          f'aliased alternative theta\' = {np.round(np.degrees(thp), 2).tolist()} deg (unique in-range alternative); '
          f'delta/k = {np.round(delta, 6).tolist()}; reciprocal vector G/k = {G.tolist()}, dual shift kappa = -G = {(-G).tolist()} k; '
          f'max rel ||R\'-R||/||R|| over 1000 random gain/power draws = {misfit:.2e} (< 1e-12: PASS); '
          f'shell mirror (theta2+pi, theta1+pi) = {np.round(np.degrees(thsh), 2).tolist()} deg (outside [0, 180])')

YL1 = 0.905                     # common top of the (a)/(b) panel letters in Fig. 1
def fig1():
    fig = plt.figure(figsize=(3.5, 2.2))
    axa = fig.add_axes([0.0, 0.0, 0.535, 0.88]); axb = fig.add_axes([0.605, 0.155, 0.39, 0.72])
    # ---- (a) orthographic view of the unit sphere ||q|| = k, n = e_z, h = k/2
    el, az = np.radians(16), np.radians(-58)
    ex = np.array([-np.sin(az), np.cos(az), 0]); vd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    ey = np.cross(vd, ex)
    pr = lambda X: np.stack([X @ ex, X @ ey], -1); vis = lambda X: X @ vd >= 0
    ax = axa; ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.12, 1.78); ax.set_ylim(-1.1, 1.45)
    t = np.linspace(0, TW, 721)
    ax.add_patch(Circle((0, 0), 1, fc='#f5f5f5', ec=GREY, lw=0.7, zorder=0))
    circ3 = lambda z0, r0: np.stack([r0 * np.cos(t), r0 * np.sin(t), np.full_like(t, z0)], 1)
    def draw3(X, color, lw, zf=2, alpha_back=0.85):
        p = pr(X); v = vis(X)
        for mask, ls, al, lw_ in [(v, '-', 1, lw), (~v, (0, (1.6, 1.4)), alpha_back, lw * 0.8)]:
            pp = p.copy(); pp[~mask] = np.nan
            if al > 0: ax.plot(pp[:, 0], pp[:, 1], color=color, lw=lw_, ls=ls, alpha=al, zorder=zf, solid_capstyle='round')
    for phi0 in np.radians([0, 60, 120]):
        draw3(np.stack([np.cos(t) * np.cos(phi0), np.cos(t) * np.sin(phi0), np.sin(t)], 1), LGREY, 0.5, zf=1, alpha_back=0)
    h = 0.5; r0 = np.sqrt(1 - h * h)
    ax.add_patch(Polygon(pr(circ3(0, 1)), closed=True, fc=GREY, alpha=0.20, ec='none', zorder=1))
    draw3(circ3(0, 1), GREY, 0.7); draw3(circ3(h, r0), TRUE_C, 0.9, zf=3); draw3(circ3(-h, r0), MIR_C, 0.9, zf=3)
    phis = az + np.radians([-42, 58, 150])
    Q = np.stack([r0 * np.cos(phis), r0 * np.sin(phis), np.full(3, h)], 1); Qm = Q * np.array([1, 1, -1])  # H_n q = q - 2h n
    o = pr(np.zeros((1, 3)))[0]; nt = pr(np.array([[0, 0, 1.34]]))[0]; ch = pr(np.array([[0, 0, h]]))[0]
    ax.add_patch(FancyArrowPatch(o, nt, arrowstyle='-|>', mutation_scale=7, lw=0.8, color='k', zorder=6, shrinkA=0, shrinkB=0))
    ax.text(nt[0] + 0.07, nt[1], r'$\mathbf{n}$', ha='left', va='top', fontsize=9)
    ax.plot(*o, 'o', ms=2, color='k', zorder=6, label='legend_origin'); ax.plot(*ch, '_', ms=5, mew=0.8, color='k', zorder=6, label='legend_tick')
    ax.text(ch[0] - 0.06, ch[1] - 0.13, r'$h$', ha='right', va='center', fontsize=9)
    ends = []
    for q, qm in zip(Q, Qm):
        a, b = pr(q[None])[0], pr(qm[None])[0]; fr = vis(q[None])[0] and vis(qm[None])[0]; ends.append((a, b))
        arrow(ax, a, b, color='k' if fr else GREY, lw=0.85 if fr else 0.6)
    for X, c, fill in [(Q, TRUE_C, True), (Qm, MIR_C, False)]:
        p = pr(X); v = vis(X)
        for j in range(3):
            ax.plot(p[j, 0], p[j, 1], 'o', ms=4.2, mec=c, mfc=(c if fill else 'white'), mew=0.9, zorder=7, alpha=1 if v[j] else 0.5)
    a, b = ends[0]
    ax.text(a[0] - 0.07, (a[1] + b[1]) / 2, r'$\boldsymbol{\delta}$', ha='right', va='center', fontsize=9)
    yl, xl = h * np.cos(el), 1.04
    ax.text(xl, yl, r'$\mathbf{n}^{\mathrm{T}}\mathbf{q}=h$', ha='left', va='center', fontsize=8, color=TRUE_C)
    ax.text(xl, 0.0, r'$\mathbf{n}^{\mathrm{T}}\mathbf{q}=0$', ha='left', va='center', fontsize=8, color=DGREY)
    ax.text(xl, -yl, r'$\mathbf{n}^{\mathrm{T}}\mathbf{q}=-h$', ha='left', va='center', fontsize=8, color=MIR_C)
    ax.text(-1.1, 0.98, r'$\|\mathbf{q}\|=k$', ha='left', va='bottom', fontsize=8, color=DGREY)
    # ---- (b) exact aliased mirror on the k-circle, L-shaped lambda/2 array (axes in units of k)
    ax = axb; ax.set_aspect('equal'); ax.set_xlim(-1.22, 1.78); ax.set_ylim(-1.18, 1.3)
    tt = np.linspace(0, np.pi, 361)
    ax.plot(np.cos(tt), np.sin(tt), color='k', lw=0.9, zorder=2)                                    # search range [0, pi]
    ax.plot(np.cos(tt + np.pi), np.sin(tt + np.pi), color=GREY, lw=0.7, ls=(0, (1.6, 1.4)), zorder=2)
    T = np.linspace(0, TW, 721); kap = -G                                                          # kappa = (2k, 0) in Lambda*
    ax.plot(kap[0] + np.cos(T), kap[1] + np.sin(T), color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=2)  # K + kappa
    q = m.u(th_true).T; qp = m.u(thp).T; qs = m.u(thsh).T; a1 = q[0] + delta                       # a1 = q'_1 + kappa
    assert np.allclose(a1, qp[0] + kap, atol=1e-12) and np.allclose(kap, [2, 0], atol=1e-12)
    arrow(ax, q[0], a1); arrow(ax, q[1], qp[1])
    ax.plot(q[:, 0], q[:, 1], 'o', ms=4.2, color=TRUE_C, zorder=7)
    for pts, c in [(qp, MIR_C), (a1[None], MIR_C), (qs, GREY)]:
        ax.plot(pts[:, 0], pts[:, 1], 'o', ms=4.2, mec=c, mfc='white', mew=0.9, zorder=7)
    L8 = dict(fontsize=8)
    ax.text(q[0, 0] - 0.03, q[0, 1] - 0.12, r'$\mathbf{q}_1$', ha='center', va='top', **L8)
    ax.text(q[1, 0] - 0.10, q[1, 1] + 0.05, r'$\mathbf{q}_2$', ha='right', va='bottom', **L8)
    ax.text(qp[1, 0] + 0.05, qp[1, 1] + 0.07, "$\\mathbf{q}$\u2032$_2$", ha='left', va='bottom', color=MIR_C, **L8)
    ax.text(qp[0, 0] - 0.08, qp[0, 1] + 0.05, "$\\mathbf{q}$\u2032$_1$", ha='right', va='bottom', color=MIR_C, **L8)
    ax.text(1.06, 0.84, "$\\mathbf{q}$\u2032$_1\\!+\\!\\boldsymbol{\\kappa}$", ha='center', va='bottom', color=MIR_C, **L8)
    ax.text(0.0, 0.80, r'$\boldsymbol{\delta}$', ha='center', va='center', **L8)
    ax.text(1.62, -1.16, r'$\mathcal{K}\!+\!\boldsymbol{\kappa}$', ha='right', va='bottom', color=DGREY, **L8)
    ax.text(0, 0.30, r'range $[0,\pi]$', ha='center', va='center', **L8)
    ax.text(0, -0.40, 'shell mirror\n(out of range)', ha='center', va='center', color=DGREY, linespacing=0.95, **L8)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r'$q_x/k$', labelpad=1); ax.set_ylabel(r'$q_y/k$', labelpad=0)
    hh = [Line2D([], [], marker='o', ls='none', ms=4.2, color=TRUE_C, label='true arrival'),
          Line2D([], [], marker='o', ls='none', ms=4.2, mec=MIR_C, mfc='white', mew=0.9, label='false (mirror) arrival')]
    fig.legend(handles=hh, loc='upper center', bbox_to_anchor=(0.5, 1.005), ncol=2, handletextpad=0.2, columnspacing=1.6, borderaxespad=0.)
    letter(fig, (0.005, YL1), '(a)'); letter(fig, (0.545, YL1), '(b)')
    return fig, [axb]          # marker-coverage check on (b); in (a) labels sit on drawn geometry by design
f, mk = fig1(); save(f, 'spl_letter_figA', mk)

# ================================================================== Fig. 2: RMSE vs N
rs = pd.read_csv(inp('rmse_summary.csv'))
CA = {10.0: OI['green'], 3.0: OI['sky'], 0.0: OI['purple']}; MA = {10.0: 'o', 3.0: 's', 0.0: '^'}
slopes = {}
for a in CA:
    s = rs[(rs.a_deg == a) & (rs.N >= 1000)]
    slopes[a] = (np.polyfit(np.log10(s.N), np.log10(s.rmse_blind_el_deg), 1)[0], np.polyfit(np.log10(s.N), np.log10(s.rmse_cal_el_deg), 1)[0])
def fig2():
    fig = plt.figure(figsize=(3.5, 2.4)); ax = fig.add_axes([0.145, 0.165, 0.835, 0.815])
    for a, c in CA.items():
        t = rs[rs.a_deg == a].sort_values('N')
        if np.isfinite(t.crb_blind_el_rms_deg).all(): ax.plot(t.N, t.crb_blind_el_rms_deg, '-', color=c, lw=1.1, zorder=2)
        ax.plot(t.N, t.rmse_blind_el_deg, MA[a], color=c, ms=4.3 if a != 0 else 4.8, zorder=4)
    t0 = rs[(rs.a_deg == 0) & (rs.N >= 1000)]; p = np.polyfit(np.log10(t0.N), np.log10(t0.rmse_blind_el_deg), 1)
    NN = np.array([1e3, 1e5]); ax.plot(NN, 10 ** np.polyval(p, np.log10(NN)), ls=(0, (1.2, 1.6)), color=CA[0.0], lw=1.1, zorder=3)
    tc = rs[rs.a_deg == 10.0].sort_values('N'); ax.plot(tc.N, tc.crb_cal_el_rms_deg, '-', color='k', lw=0.9, zorder=2)
    for a in CA:
        t = rs[rs.a_deg == a].sort_values('N'); ax.plot(t.N, t.rmse_cal_el_deg, 'x', color='k', ms=3.8, mew=0.8, zorder=4)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(70, 5e5); ax.set_ylim(2.0e-3, 3.2)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5]); ax.spines['bottom'].set_bounds(70, 1.4e5)
    ax.xaxis.set_minor_locator(FixedLocator([k * 10 ** e for e in range(1, 6) for k in range(2, 10) if 70 <= k * 10 ** e <= 1.4e5]))
    ax.set_xlabel(r'snapshots $N$', labelpad=1); ax.set_ylabel('elevation RMSE (deg)', labelpad=1)
    L8 = dict(fontsize=8, va='center', ha='left'); xr = 1.45e5
    last = rs[rs.N == rs.N.max()].set_index('a_deg')
    for a in CA: ax.text(xr, last.loc[a, 'rmse_blind_el_deg'], r'$a=%g$°' % a, color=CA[a], **L8)
    ax.text(xr, last.loc[10.0, 'rmse_cal_el_deg'], 'calibrated\n(all $a$)', color='k', linespacing=0.95, **L8)
    ax.text(1.05e3, 1.18, r'$\mathrm{CRB}=\infty$; slope $%.2f$ (fit, $N\geq10^3$)' % p[0], color=CA[0.0], fontsize=8, ha='left', va='bottom')
    hh = [Line2D([], [], color='0.35', marker='o', ls='none', ms=4.3, label='blind estimate'),
          Line2D([], [], color='0.35', lw=1.1, label='blind CRB'),
          Line2D([], [], color='k', marker='x', ls='none', ms=3.8, mew=0.8, label='calibrated estimate'),
          Line2D([], [], color='k', lw=0.9, label='calibrated CRB')]
    ax.legend(handles=hh, loc='lower left', handlelength=1.5, borderaxespad=0.15, labelspacing=0.25, handletextpad=0.5)
    return fig, [ax], p
f, mk, p2 = fig2(); save(f, 'spl_letter_figB', mk)
cc = rs.pivot(index='N', columns='a_deg', values='crb_cal_el_rms_deg')
QA.append('Fig.2 numbers: log-log slopes over N >= 1e3 (blind, calibrated): ' +
          '; '.join(f'a={a:g}: {sb:.3f}, {sc:.3f}' for a, (sb, sc) in slopes.items()) +
          f'; a=0 fit plotted: slope {p2[0]:.4f}; blind RMSE/CRB (a>0) range {rs[rs.a_deg > 0].rmse_over_crb_blind.min():.3f}-'
          f'{rs[rs.a_deg > 0].rmse_over_crb_blind.max():.3f}; calibrated RMSE/CRB range {rs.rmse_over_crb_cal.min():.3f}-'
          f'{rs.rmse_over_crb_cal.max():.3f}; calibrated-CRB spread across a <= {((cc.max(axis=1) - cc.min(axis=1)) / cc.mean(axis=1)).max():.4f} '
          f'(relative); trials per point {sorted(rs.n_trials.unique().tolist())}; blind outlier fraction max {rs.outlier_frac_blind.max()}; '
          f'blind FIM null directions at a=0: {sorted(rs[rs.a_deg == 0].blind_n_null.unique().tolist())}')

# ================================================================== Fig. 3: dispersion
ex = pd.read_csv(inp('dispersion_exact.csv')); ex['KL'] = ex.kl_min_mirror_basin
fs = pd.read_csv(inp('dispersion_finiteN_summary_with_prediction.csv'))
CM = {'delay': OI['orange'], 'delay+phase': OI['blue']}
BR = {'rayleigh_thin': dict(m='o', ls='-', fill=True, lab='thin layer'),
      'rayleigh_thick': dict(m='s', ls=(0, (3.5, 1.5)), fill=False, lab='thick layer'),
      'affine': dict(m='^', ls=(0, (1, 1.3)), fill=False, lab=r'affine $k(\omega)$')}
X_EM = 3.2e-5
ZERO_TOL = 1e-12; FLOOR = 1e-8          # |KL| <= ZERO_TOL is drawn on the '0' row of the broken log axis
def ybreak(ax, yv):
    lo, hi = np.log10(ax.get_ylim()); yf = (np.log10(yv) - lo) / (hi - lo); tr = ax.transAxes
    ax.add_patch(Rectangle((-0.03, yf - 0.012), 0.06, 0.024, transform=tr, fc='white', ec='none', clip_on=False, zorder=10))
    for s in (-0.012, 0.012):
        ax.plot([-0.0175, 0.0175], [yf + s - 0.009, yf + s + 0.009], transform=tr, color='k', lw=0.6, clip_on=False, zorder=11, label='legend_break')
kl_slopes = {}
for br in BR:
    for mo in CM:
        t = ex[(ex.branch == br) & (ex.model == mo) & (ex.KL > ZERO_TOL) & (ex.dv_over_v < 0.01)]
        if len(t) > 2: kl_slopes[(br, mo)] = np.polyfit(np.log(t.dv_over_v), np.log(t.KL), 1)[0]
AH3, YL3, LEG3, COLSP3 = 0.645, 0.868, (0.0, 1.0), 0.9   # axes height, panel-letter top, legend anchor, column gap
def fig3():
    fig = plt.figure(figsize=(3.5, 2.4))
    axa = fig.add_axes([0.13, 0.165, 0.355, AH3]); axb = fig.add_axes([0.63, 0.165, 0.355, AH3])
    ax = axa
    for br, s in BR.items():
        for mo in CM:
            t = ex[(ex.branch == br) & (ex.model == mo)].sort_values('dv_over_v'); pos = t[t.KL > ZERO_TOL]
            if len(pos): ax.plot(pos.dv_over_v, pos.KL, ls=s['ls'], marker=s['m'], color=CM[mo], lw=0.9, ms=2.8,
                                 mfc=CM[mo] if s['fill'] else 'white', mew=0.7, zorder=3)
            z = t[t.KL <= ZERO_TOL]
            if len(z): ax.plot(z.dv_over_v, np.full(len(z), FLOOR), s['m'], color=CM[mo], ms=2.8, mfc='white', mew=0.7, zorder=4)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1.2e-5, 0.35); ax.set_ylim(FLOOR * 0.45, 3e3)
    ax.set_yticks([FLOOR, 1e-6, 1e-4, 1e-2, 1e0, 1e2])
    ax.set_yticklabels(['0', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$', r'$10^{0}$', r'$10^{2}$'])
    ax.yaxis.set_minor_locator(FixedLocator([10.0 ** e for e in range(-7, 3)])); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_ylabel('KL to mirror (nats/snapshot)', labelpad=1); ax.set_xlabel(r'$\Delta v/v$ across band', labelpad=1)
    fig.canvas.draw(); ybreak(ax, 10 ** -7.5)
    ax.text(X_EM, FLOOR * 1.7, 'exact mirror', fontsize=8, color=CM['delay+phase'], ha='left', va='bottom')   # clear of break glyph
    sd = [kl_slopes[(b, 'delay')] for b in BR]
    ax.text(0.33, 2e-6, 'slope %.1f' % np.mean(sd), fontsize=8, color=CM['delay'], ha='right', va='bottom')
    hb = [Line2D([], [], color='0.3', ls=BR[b]['ls'], marker=BR[b]['m'], ms=2.8, lw=0.9, mfc='0.3' if BR[b]['fill'] else 'white',
                 mew=0.7, label=BR[b]['lab']) for b in BR]
    ax.legend(handles=hb, loc='upper left', handlelength=1.8, borderaxespad=0.0, borderpad=0.2, labelspacing=0.15, handletextpad=0.4, bbox_to_anchor=(0.0, 1.02))
    ax = axb; ff = fs[fs.branch == 'rayleigh_thin']
    ax.axhline(0.5, color=GREY, lw=0.6, ls=(0, (4, 2)), zorder=0)
    LSN = {100: (0, (1, 1.3)), 1000: '-'}
    for mo in CM:
        for N in [100, 1000]:
            t = ff[(ff.model == mo) & (ff.N == N)].sort_values('dv_over_v')
            ax.plot(t.dv_over_v, t.p_pred_LLR, ls=LSN[N], color=CM[mo], lw=0.9, zorder=2)
            ax.plot(t.dv_over_v, t.p_mirror, 'o', color=CM[mo], ms=3.0, mfc='white' if N == 100 else CM[mo], mew=0.7, ls='none', zorder=3)
    ax.set_xscale('log'); ax.set_xlim(1.2e-4, 0.2); ax.set_ylim(-0.03, 0.6); ax.set_xticks([1e-3, 1e-2, 1e-1]); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel('P(ML selects mirror)', labelpad=1); ax.set_xlabel(r'$\Delta v/v$ across band', labelpad=1)
    # one merged legend block (2 rows x 3 columns): colour = sensor model (both panels); N style and ML/LLR glyphs (panel b)
    hm = [Line2D([], [], color=CM['delay'], lw=1.4, label='clock delay'),
          Line2D([], [], color=CM['delay+phase'], lw=1.4, label='delay + const. phase'),
          Line2D([], [], color='0.3', marker='o', mfc='white', mew=0.7, ms=3, ls=LSN[100], lw=0.9, label='$N=100$'),
          Line2D([], [], color='0.3', marker='o', ms=3, ls='-', lw=0.9, label='$N=1000$'),
          Line2D([], [], color='0.3', marker='o', ms=3, ls='none', label='(b) ML, simulated'),
          Line2D([], [], color='0.3', lw=0.9, label='(b) LLR approx.')]
    fig.legend(handles=hm, loc='upper left', bbox_to_anchor=LEG3, ncol=3, handlelength=1.8, labelspacing=0.2,
               columnspacing=COLSP3, handletextpad=0.4, borderaxespad=0.1)
    letter(fig, (0.005, YL3), '(a)'); letter(fig, (0.505, YL3), '(b)')
    return fig, [axa, axb]
f, mk = fig3(); save(f, 'spl_letter_figC', mk)
z = ex[ex.KL.abs() <= ZERO_TOL]; okp = fs.p_pred_LLR.notna(); th = fs[fs.branch == 'rayleigh_thin']
QA.append('Fig.3 numbers: KL-vs-dv/v log-log slopes (dv/v < 0.01): ' + '; '.join(f'{b}/{mo}: {v:.3f}' for (b, mo), v in kl_slopes.items()) +
          f'; exact-zero rows (|KL| <= 1e-12): {z.groupby(["branch", "model"]).size().to_dict()}, max |KL| {z.KL.abs().max():.1e}; '
          f'nondispersive control dv/v = {ex[ex.branch == "nondispersive"].dv_over_v.iloc[0]:.1e} (not plottable on log axis); '
          f'panel (b) thin-branch cells {len(th)}, trials per cell {sorted(th.n.unique().tolist())}, ties {th.p_tie.sum():.0f}; '
          f'LLR |P_sim - P_pred| median: thin {np.median(np.abs(th.p_mirror - th.p_pred_LLR)):.3f} (n={len(th)}), '
          f'all non-control cells {np.median(np.abs(fs[okp].p_mirror - fs[okp].p_pred_LLR)):.3f} (n={okp.sum()})')
open('figure_qa_final.txt', 'w').write('\n'.join(QA) + '\n')
print('\n'.join(QA))
