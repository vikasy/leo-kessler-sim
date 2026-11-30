"""Inclination-resolved collision kernel for circular co-altitude populations.

rate_12 = N1 N2 sigma v_c Khat(i1,i2) / (4 pi r^2 dh)

Khat = 2 * Int p1(phi) p2(phi) vbar(phi)/cos(phi) dphi, with
p(phi) = cos(phi)/(pi sqrt(sin^2 i - sin^2 phi)) the latitude residence pdf and
vbar the heading-averaged relative speed in units of circular speed.
Khat = 4/3 would be the isotropic-gas value."""
import numpy as np

def khat(i1, i2, n=4000):
    i1p, i2p = min(i1, np.pi - i1), min(i2, np.pi - i2)
    lo, hi = (i1, i2) if i1p <= i2p else (i2, i1)      # lo = smaller latitude reach
    lop, hip = min(i1p, i2p), max(i1p, i2p)
    th = (np.arange(n) + 0.5) / n * np.pi - np.pi / 2   # sin(phi) = sin(lop) sin(th)
    sphi = np.sin(lop) * np.sin(th); cphi = np.sqrt(1 - sphi**2)
    # p_lo dphi = dth/pi exactly under the substitution
    p_hi = cphi / (np.pi * np.sqrt(np.maximum(np.sin(hip)**2 - sphi**2, 1e-300)))
    e1, e2 = np.cos(lo) / cphi, np.cos(hi) / cphi       # east components (signed)
    n1 = np.sqrt(np.maximum(1 - e1**2, 0)); n2 = np.sqrt(np.maximum(1 - e2**2, 0))
    vbar = 0.5 * (np.hypot(e1 - e2, n1 - n2) + np.hypot(e1 - e2, n1 + n2))
    return 2 * np.sum(p_hi * vbar / cphi) * (np.pi / n) / np.pi

def build(dinc=2.0):
    c = np.radians(np.arange(dinc / 2, 180, dinc)); m = len(c)
    K = np.zeros((m, m))
    for a in range(m):
        for b in range(a, m):
            K[a, b] = K[b, a] = khat(c[a], c[b], 1500)
    return K

def mc_check(i1, i2, n=6_000_000, eps=0.03, seed=1):
    """Brute-force check: random node/phase pairs; proximity-weighted relative speed."""
    rng = np.random.default_rng(seed)
    def state(i):
        O = rng.uniform(0, 2*np.pi, n); u = rng.uniform(0, 2*np.pi, n)
        cu, su, cO, sO, ci, si = np.cos(u), np.sin(u), np.cos(O), np.sin(O), np.cos(i), np.sin(i)
        r = np.stack([cO*cu - sO*su*ci, sO*cu + cO*su*ci, su*si])
        v = np.stack([-cO*su - sO*cu*ci, -sO*su + cO*cu*ci, cu*si])
        return r, v
    r1, v1 = state(i1); r2, v2 = state(i2)
    close = np.sum((r1 - r2)**2, axis=0) < eps**2
    vrel = np.sqrt(np.sum((v1 - v2)**2, axis=0))[close]
    frac_iso = eps**2 / 4.0                              # cap area / sphere area
    return vrel.sum() / n / frac_iso, close.sum()

if __name__ == "__main__":
    for a, b in [(53, 53), (30, 30), (97.7, 97.7), (30, 97.7), (53, 80), (53, 97), (29, 31)]:
        k = khat(np.radians(a), np.radians(b)); m, cnt = mc_check(np.radians(a), np.radians(b))
        print(f"i=({a},{b})  Khat={k:.3f}  MC={m:.3f} (n={cnt})  v1-equiv(8km/s /0.8 /7.59)={8/0.8/7.59:.3f}")
    K = build(); np.save("khat_2deg.npy", K); print("K range", K.min(), K.max())
