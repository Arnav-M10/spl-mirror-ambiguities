"""
Follow-up to ramamohan_setting_check.py: the multistart search found EXACT alternative solutions with
both DOAs inside the paper's [0, pi] range for the L-shaped (d = lambda/2) and hexagonal UCA (r = lambda/2)
arrays. Hypothesis: lattice-aliased ramp ambiguity. If all sensors lie on a lattice L (p_1 = 0), and
L* = {G : p.G in Z for all p in L} (u-units), then with gain ramp g' = g exp(-j 2 pi p.delta),
  u'_n = u_n + delta + G_n,  |u'_n| = 1,  G_n in L*  (different G_n per source allowed)
gives R' = R exactly. For N = 2 (WLOG G_2 = 0, G_1 = G != 0), delta lies on the intersection of the unit
circles centred at -u_2 and -(u_1 + G); this requires |u_1 - u_2 + G| <= 2, so for a square lattice of
spacing d an aliased ambiguity can exist only if 1/d <= 4, i.e. d >= lambda/4.
This script (i) constructs these ambiguities and verifies R' = R; (ii) counts, over random source pairs in
[0, pi]^2, how often at least one exact alternative with both DOAs in [0, pi] exists, versus spacing;
(iii) checks N = 3; (iv) multistart on a NON-lattice 8-element UCA as control.
"""
import numpy as np, itertools, time
from multiprocessing import Pool
import sys, os
sys.path.insert(0, os.getcwd())
import ramamohan_setting_check as m
TWO_PI = 2 * np.pi

def lshape(d, n=3):
    pts = [[0, 0]] + [[k * d, 0] for k in range(1, n + 1)] + [[0, k * d] for k in range(1, n + 1)]
    return np.array(pts, float), np.array([[d, 0], [0, d]])            # positions, lattice basis rows

def hexuca(r):
    ang = TWO_PI * np.arange(6) / 6
    U = r * np.stack([np.cos(ang), np.sin(ang)], 1)
    return U - U[0], np.array([[r, 0], [r / 2, r * np.sqrt(3) / 2]])

def recip(Bas, kmax=6):
    Binv = np.linalg.inv(Bas)                                            # G = Binv @ mvec  => b_i . G = m_i
    Gs = [Binv @ np.array(mv, float) for mv in itertools.product(range(-kmax, kmax + 1), repeat=2) if any(mv)]
    return [G for G in Gs if np.linalg.norm(G) <= 4.0 + 1e-9]

def circ_int(c1, c2):
    """intersection of unit circles centred c1, c2"""
    dvec = c2 - c1; dd = np.linalg.norm(dvec)
    if dd > 2 or dd < 1e-12: return []
    a = dd / 2; hgt = np.sqrt(max(1 - a * a, 0)); mid = c1 + dvec / 2; perp = np.array([-dvec[1], dvec[0]]) / dd
    return [mid + hgt * perp, mid - hgt * perp]

def aliased_alternatives(u1, u2, Gs):
    out = []
    for G in Gs + [np.zeros(2)]:
        for delta in circ_int(-u2, -(u1 + G)):
            up1, up2 = u1 + delta + G, u2 + delta
            out.append((delta, G, up1, up2))
    return out

def main():
    log = open('ramamohan_lattice_followup_log.txt', 'w')
    def pr(*a):
        s = ' '.join(str(v) for v in a); print(s); log.write(s + '\n'); log.flush()
    rng = np.random.default_rng(7)
    pr('# lattice-aliasing follow-up;', time.strftime('%Y-%m-%d %H:%M'))
    configs = [('Lshape_M7_d0.50', *lshape(0.5)), ('Lshape_M7_d0.40', *lshape(0.4)), ('Lshape_M7_d0.30', *lshape(0.3)),
               ('Lshape_M7_d0.26', *lshape(0.26)), ('Lshape_M7_d0.24', *lshape(0.24)), ('hexUCA_M6_r0.50', *hexuca(0.5)),
               ('hexUCA_M6_r0.30', *hexuca(0.3)), ('hexUCA_M6_r0.25', *hexuca(0.25))]
    pr('\n## (i)+(ii) N=2, 2000 random pairs theta ~ U(0,pi)^2: fraction with >=1 exact alternative having both DOAs in [0,pi]')
    for name, P, Bas in configs:
        Gs = recip(Bas); M = P.shape[0]
        # lattice check: all p in L
        coef = np.linalg.solve(Bas.T, P.T); assert np.allclose(coef, np.round(coef), atol=1e-9)
        nhit = 0; maxerr = 0.0; ex = None; mind = []
        for t in range(2000):
            th = np.sort(rng.uniform(0, np.pi, 2)); uu = m.u(th); u1, u2 = uu[:, 0], uu[:, 1]
            hit = False
            for delta, G, up1, up2 in aliased_alternatives(u1, u2, Gs):
                thp = np.mod(np.arctan2([up1[1], up2[1]], [up1[0], up2[0]]), TWO_PI)
                if np.all(thp <= np.pi + 1e-12) and m.circ_set_dist(thp, th) > np.deg2rad(0.5):
                    ss = rng.uniform(0.5, 2, 2); sn = np.full(M, 0.1)
                    g = rng.uniform(0.5, 2, M) * np.exp(1j * rng.uniform(-np.pi, np.pi, M)); g[0] = 1
                    gp = g * np.exp(-1j * TWO_PI * (P @ delta))
                    R = m.cov(P, g, th, ss, sn); Rp = m.cov(P, gp, thp, ss, sn)
                    err = np.linalg.norm(Rp - R) / np.linalg.norm(R); maxerr = max(maxerr, err)
                    if err < 1e-10:
                        hit = True; mind.append(np.rad2deg(m.circ_set_dist(thp, th)))
                        if ex is None: ex = (np.rad2deg(th), np.rad2deg(thp), G, err)
            nhit += hit
        pr(f'  {name}: |G|min = {min(np.linalg.norm(G) for G in Gs) if Gs else np.inf:.3f}; pairs with exact in-range alternative: '
           f'{nhit}/2000; max rel|R\'-R| over all in-range candidates = {maxerr:.1e}'
           + (f'; example truth {np.round(ex[0],2).tolist()} -> alt {np.round(ex[1],2).tolist()} (G={np.round(ex[2],3).tolist()})' if ex else ''))

    pr('\n## (iii) N=3, Lshape d=0.5 and hexUCA r=0.5, 2000 random triples in [0,pi]: exact aliased alternatives (tol 1e-9 on |u\'|=1)')
    for name, P, Bas in [configs[0], configs[5]]:
        Gs = recip(Bas) + [np.zeros(2)]; cnt = 0
        for t in range(2000):
            th = rng.uniform(0, np.pi, 3); U = m.u(th)
            found = False
            for G1 in Gs:
                for G2 in Gs:
                    for delta in circ_int(-U[:, 2], -(U[:, 0] + G1)):
                        up = [U[:, 0] + delta + G1, U[:, 1] + delta + G2, U[:, 2] + delta]
                        if abs(np.linalg.norm(up[1]) - 1) < 1e-9 and np.linalg.norm(delta) > 1e-9 + 0:
                            thp = np.mod(np.arctan2([x[1] for x in up], [x[0] for x in up]), TWO_PI)
                            if m.circ_set_dist(thp, th) > 1e-6: found = True
            cnt += found
        pr(f'  {name}: triples with an exact aliased alternative (any azimuth): {cnt}/2000')

    pr('\n## (iv) control: NON-lattice UCA, M=8, r=0.5 lambda; N=2; multistart, DOA bounds [0,pi]; 6 scenarios x 120 starts')
    ang = TWO_PI * np.arange(8) / 8; U8 = 0.5 * np.stack([np.cos(ang), np.sin(ang)], 1); P8 = U8 - U8[0]
    pool = Pool(12)
    for t in range(6):
        th = np.sort(rng.uniform(0.1, np.pi - 0.1, 2)); ss = rng.uniform(0.5, 2, 2); sn = np.full(8, 0.1)
        g = rng.uniform(0.5, 2, 8) * np.exp(1j * rng.uniform(-np.pi, np.pi, 8)); g[0] = 1
        R = m.cov(P8, g, th, ss, sn)
        ba, na, nt, bth = m.multistart(P8, R, sn, 2, False, 0.0, np.pi, th, 120, 777 + 1000 * t, pool)
        pr(f'  UCA_M8_r0.5 scen {t}: truth {np.round(np.rad2deg(th),2).tolist()}: reached {nt}/120; exact alternatives {na}/120; best alt misfit {ba:.2e}')
    pool.close(); log.close()

if __name__ == '__main__':
    t0 = time.time(); main(); print('elapsed', round(time.time() - t0, 1), 's')
