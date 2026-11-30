#!/usr/bin/env python3
"""
leo-kessler-sim v2 — multi-shell cascade simulator with generation-resolved
reproduction numbers.

What changed relative to v1 (kessler_sim.py), and why (see paper Section 3):
  * solar-cycle-resolved NRLMSIS density table rho(h, F10.7)      (review M2)
  * King-Hele orbit-averaged drag for eccentric orbits            (review M3)
  * arbitrary multi-shell fleets with orbit-raising and disposal
    traffic as explicit transit objects                           (review M4)
  * exact inclination-resolved collision kernel (kernel.py)       (review M7)
  * catalogue latency: new fragments are unavoidable until tracked (review M8)
  * 40 J/g test per projectile, cratering ejecta, mass-conserving
    breakup                                                       (review M9)
  * generation tags + analytic accumulators -> next-generation
    reproduction numbers r_BB, r_BD, r_DB                         (review M1)
  * static background flux (>10 cm and 1-10 cm)                   (minor 1)
The controlled fleet is a per-shell stock (it never leaves its slots); every
uncontrolled object (derelict, fragment, transit satellite) is propagated
individually.  Units: SI.
"""
import os
import numpy as np
from scipy.special import ive

MU, RE = 3.986004418e14, 6378.137e3
YR = 365.25 * 86400.0
_HERE = os.path.dirname(os.path.abspath(__file__))
_ATM = dict(np.load(os.path.join(_HERE, "atmos_msis.npz")))
_KHAT = np.minimum(np.load(os.path.join(_HERE, "khat_2deg.npy")), 20.0)
DINC = 2.0
NI = _KHAT.shape[0]

T_UP, T_DN, DER, FRAG, SMALL = 0, 1, 2, 3, 4


class SatType:
    def __init__(s, name="starlink", mass=260.0, r_bus=2.0, r_env=2.0,
                 a_act=5.0, a_der=12.5, cd=2.2):
        s.name, s.mass, s.r_bus, s.r_env = name, mass, r_bus, r_env
        s.a_act, s.a_der, s.cd = a_act, a_der, cd


STARLINK = SatType()
# Data-centre class: assumptions bracketed by SpaceX's stated limits
# (< 4,000 kg, < 1,500 m^2 of array); AI1 ~ 2.3-3.3 t, 75 m span, 210 kW.
DATACENTER = SatType("datacenter", mass=2800.0, r_bus=2.6, r_env=17.8,   # bus area 21 m^2 = SpaceX's filed ceiling
                     a_act=100.0, a_der=500.0)


class Shell:
    def __init__(s, h_lo, h_hi, inc_deg, n, sat=STARLINK, name=""):
        s.h_lo, s.h_hi, s.inc, s.n, s.sat, s.name = h_lo * 1e3, h_hi * 1e3, np.radians(inc_deg), n, sat, name


class Cfg:
    shells = None
    # operations
    eta = 0.99            # avoidance effectiveness vs tracked objects
    pmd = 0.95            # disposal success
    fail = 0.005          # /yr random failure
    life = 7.0            # yr
    tau_cat = 30.0        # days, e-folding time to catalogue a new fragment
    transit = True
    inj_alt = 350e3
    rate_up = 5e3 / 86400.0     # m/s orbit raising
    rate_dn = 5e3 / 86400.0     # m/s active descent
    dn_exit = 300e3
    ramp = None           # list of (t_yr, fraction) deployment milestones
    # atmosphere
    solar = "cycle"       # "cycle" | "static"
    f107_static = 110.0
    rho_scale = 1.0
    drag_sigma = 0.20
    # environment
    bg_scale = 1.0
    bg_n10_leo = 34000.0  # >10 cm non-manoeuvrable objects resident in LEO (assumed 60% of MASTER-8 non-active total)
    bg_n1_leo = 0.45e6    # 1-10 cm objects resident in LEO (assumed 30% of MASTER-8 total)
    bg_fcat = 0.5         # fraction of >10 cm background able to shatter the satellite
    bg_m1 = 0.0035        # kg, yield-equivalent mass of a 1-10 cm background object, (E[m^0.75])^(4/3)
    # breakup
    sbm_scale = 1.0
    n_small_super = 200
    ejecta = True
    p_kill = 1.0          # probability that a non-shattering hit (>1 cm) on the bus disables the satellite
    ej_every = 3          # steps between pooled ejecta releases
    v_imp = 10e3          # m/s, impact speed for the 40 J/g test and cratering yield
    # strike
    strike_year = 20.0    # None -> no strike
    strike_shell = 0
    imp_mass = 10.0
    # numerics
    years = 60.0
    dt = 5 * 86400.0
    bin_lo, bin_hi, bin_w = 200e3, 2100e3, 5e3
    reentry = 200e3
    spinup = 15.0
    max_frag = 400000
    max_cat_step = 50
    max_cat = 1500        # sampled catastrophic collisions before a run is declared runaway
    screen_ratio = 6.4e4  # manoeuvres per unmitigated collision: 2 s^2 ln(Pc_max/Pc_t)/r^2, s=300 m, Pc_t=3e-7
    legacy = None         # dict for the LEGEND-like benchmark
    gov = None            # shell governor (Part II): dict(P=constants, tauF=[[F...],[tau...]], R_hi, R_lo, hold, posture, s_post)


class Pop:
    F = ("a", "e", "inc", "B", "mass", "rbus", "reff", "w", "tcat", "born")

    def __init__(s, cap=20000):
        for f in s.F:
            setattr(s, f, np.zeros(cap))
        s.cls = np.zeros(cap, np.int8); s.gen = np.zeros(cap, np.int16)
        s.shell = np.zeros(cap, np.int16); s.cat = np.zeros(cap, bool)
        s.alive = np.zeros(cap, bool); s.n = 0

    def _grow(s, need):
        cap = len(s.a)
        if s.n + need <= cap:
            return
        live = np.nonzero(s.alive[:s.n])[0]
        if len(live) + need < 0.6 * cap:                       # compact
            for f in s.F + ("cls", "gen", "shell", "cat", "alive"):
                arr = getattr(s, f); arr[:len(live)] = arr[live]
            s.alive[len(live):s.n] = False; s.n = len(live)
            return
        new = max(2 * cap, s.n + need)
        for f in s.F + ("cls", "gen", "shell", "cat", "alive"):
            arr = getattr(s, f); ext = np.zeros(new, arr.dtype); ext[:cap] = arr; setattr(s, f, ext)

    def add(s, m, cls, **kw):
        if m <= 0:
            return np.zeros(0, int)
        s._grow(m); sl = slice(s.n, s.n + m)
        for f in s.F:
            getattr(s, f)[sl] = kw.get(f, 1.0 if f == "w" else 0.0)
        s.cls[sl] = cls; s.gen[sl] = kw.get("gen", 0); s.shell[sl] = kw.get("shell", -1)
        s.cat[sl] = kw.get("cat", False); s.alive[sl] = True
        s.n += m
        return np.arange(sl.start, sl.stop)


def f107_series(rng, years, dt):
    """Synthetic 11-yr cycles: F10.7 = 68 + A_c * shape(phase); cycle amplitudes
    drawn U(60,150) (smoothed maxima 128-218 sfu), random initial phase."""
    t = np.arange(int(years * YR / dt) + 2) * dt / YR
    ph0 = rng.uniform(0, 11.0); amps = rng.uniform(60, 150, int(years / 11) + 3)
    tt = t + ph0; c = (tt // 11.0).astype(int); ph = (tt % 11.0) / 11.0
    return 68.0 + amps[c] * np.sin(np.pi * ph ** 0.8) ** 2


class Atmos:
    def __init__(s):
        s.F, s.alt, s.lr = _ATM["F"], _ATM["alt_km"] * 1e3, np.log(_ATM["rho"])

    def profile(s, f107):
        f = np.clip(f107, s.F[0], s.F[-1]); j = np.clip(np.searchsorted(s.F, f) - 1, 0, len(s.F) - 2)
        x = (f - s.F[j]) / (s.F[j + 1] - s.F[j])
        lr = (1 - x) * s.lr[j] + x * s.lr[j + 1]
        H = -np.gradient(s.alt, edge_order=1) / np.gradient(lr)
        return lr, H


def bg_profile(hc, cfg):
    """Static background spatial density [1/m^3] of non-manoeuvrable >10 cm and
    1-10 cm objects: catalogue-shaped altitude profile normalised to LEO totals."""
    def shp(hk):
        return (0.60 * np.exp(-0.5 * ((hk - 800) / 110) ** 2) / 110
                + 0.20 * np.exp(-0.5 * ((hk - 1420) / 100) ** 2) / 100
                + 0.03 * np.exp(-0.5 * ((hk - 600) / 150) ** 2) / 150
                + 0.17 * ((hk > 900) & (hk < 2000)) / 1100.0)
    shape = shp(hc / 1e3)
    hh = np.arange(200e3, 2000e3, 1e3)
    norm = np.sum(shp(hh / 1e3) * 4 * np.pi * (RE + hh) ** 2 * 1e3)
    return cfg.bg_scale * cfg.bg_n10_leo * shape / norm, cfg.bg_scale * cfg.bg_n1_leo * shape / norm


def breakup(o, cfg, rng, alt, inc, m_tot, gen, t, mcrit):
    """NASA SBM catastrophic breakup, mass-conserving, with catalogue latency."""
    a0 = RE + alt; v0 = np.sqrt(MU / a0)
    n_tr = int(cfg.sbm_scale * 0.1 * m_tot ** 0.75 * 0.1 ** -1.71)
    n_sm = int(cfg.sbm_scale * 0.1 * m_tot ** 0.75 * 0.01 ** -1.71) - n_tr
    out = []
    for lo, hi, n_real, n_mod, cls in ((0.1, 1.0, n_tr, n_tr, FRAG),
                                       (0.01, 0.1, n_sm, min(cfg.n_small_super, n_sm), SMALL)):
        if n_mod <= 0:
            continue
        q = rng.uniform(size=n_mod)
        lc = (lo ** -1.71 + q * (hi ** -1.71 - lo ** -1.71)) ** (-1 / 1.71)
        am = 10 ** rng.normal(np.log10(0.05 * (lc / 0.1) ** -0.5), 0.3)
        mass = np.maximum(0.556945 * lc ** 2.0047 / am, 1e-5)
        out.append([lc, am, mass, n_real / n_mod, cls])
    tot = sum((p[2] * p[3]).sum() for p in out)
    scale = min(1.0, m_tot / tot) if tot > 0 else 1.0            # mass conservation (M9)
    for lc, am, mass, w, cls in out:
        n = len(lc); mass = mass * scale
        dv = np.minimum(10 ** rng.normal(0.9 * np.log10(am) + 2.9, 0.4), 1500.0)
        th = np.arccos(rng.uniform(-1, 1, n)); ph = rng.uniform(0, 2 * np.pi, n)
        dvr, dvs, dvw = dv * np.sin(th) * np.cos(ph), dv * np.sin(th) * np.sin(ph), dv * np.cos(th)
        vs = v0 + dvs; v2 = dvr ** 2 + vs ** 2 + dvw ** 2
        an = np.clip(1.0 / np.maximum(2.0 / a0 - v2 / MU, 1e-12), RE + 120e3, RE + 4000e3)
        e2 = np.clip(1.0 - a0 ** 2 * (vs ** 2 + dvw ** 2) / (MU * an), 0.0, 0.9)
        o.add(n, cls, a=an, e=np.sqrt(e2), inc=np.clip(np.abs(inc + np.arctan2(dvw, vs)), 0, np.pi),
              B=2.2 * am, mass=mass, rbus=lc / 2, reff=lc / 2, w=w, gen=gen,
              tcat=t + rng.exponential(cfg.tau_cat * 86400.0, n), born=t, cat=mass >= mcrit)
    return n_tr


def ejecta(o, cfg, rng, alts, incs, n_real, gen, t, n_mod=2):
    """Cratering ejecta (1-10 cm) from non-catastrophic hits, pooled per altitude bin."""
    m = len(alts) * n_mod
    if m == 0:
        return
    a0 = np.repeat(RE + alts, n_mod); v0 = np.sqrt(MU / a0); inc = np.repeat(incs, n_mod)
    q = rng.uniform(size=m)
    lc = (0.01 ** -1.71 + q * (0.1 ** -1.71 - 0.01 ** -1.71)) ** (-1 / 1.71)
    am = 10 ** rng.normal(np.log10(0.05 * (lc / 0.1) ** -0.5), 0.3)
    dv = np.minimum(10 ** rng.normal(0.9 * np.log10(am) + 2.9, 0.4), 1500.0)
    th = np.arccos(rng.uniform(-1, 1, m)); ph = rng.uniform(0, 2 * np.pi, m)
    dvr, dvs, dvw = dv * np.sin(th) * np.cos(ph), dv * np.sin(th) * np.sin(ph), dv * np.cos(th)
    vs = v0 + dvs; v2 = dvr ** 2 + vs ** 2 + dvw ** 2
    an = np.clip(1.0 / np.maximum(2.0 / a0 - v2 / MU, 1e-12), RE + 120e3, RE + 4000e3)
    e2 = np.clip(1.0 - a0 ** 2 * (vs ** 2 + dvw ** 2) / (MU * an), 0.0, 0.9)
    o.add(m, SMALL, a=an, e=np.sqrt(e2), inc=np.clip(np.abs(inc + np.arctan2(dvw, vs)), 0, np.pi),
          B=2.2 * am, mass=np.maximum(0.556945 * lc ** 2.0047 / am, 1e-5), rbus=lc / 2, reff=lc / 2,
          w=np.repeat(n_real, n_mod) / n_mod, gen=gen, tcat=t, born=t)


def run(cfg, seed):
    rng = np.random.default_rng(seed)
    S = cfg.shells; ns = len(S)
    sat0 = S[0].sat
    mref = sat0.mass + cfg.imp_mass
    mcrit = 8e4 * sat0.mass / cfg.v_imp ** 2                  # 40 J/g on the satellite mass
    w_ss = (2 * sat0.mass / mref) ** 0.75                     # sat-sat breakup, strike-equivalents
    yej = lambda m75: 0.1 * m75 * ((cfg.v_imp / 1e3) ** 2) ** 0.75 * (0.01 ** -1.71 - 0.1 ** -1.71)   # m75 = E[m_p^0.75]

    edges = np.arange(cfg.bin_lo, cfg.bin_hi + cfg.bin_w, cfg.bin_w); nb = len(edges) - 1
    hc = 0.5 * (edges[:-1] + edges[1:]); rc = RE + hc
    pref = np.sqrt(MU / rc) * cfg.dt / (4 * np.pi * rc ** 2 * cfg.bin_w)
    atm = Atmos()
    nsteps = int(cfg.years * YR / cfg.dt)
    f107 = f107_series(rng, cfg.years, cfg.dt) if cfg.solar == "cycle" else np.full(nsteps + 2, cfg.f107_static)

    # background
    n10, n1 = bg_profile(hc, cfg)
    vol = 4 * np.pi * rc ** 2 * cfg.bin_w
    pbg = np.zeros(NI); pbg[int(60 / DINC):int(104 / DINC)] = 1.0; pbg /= pbg.sum()
    KBG = _KHAT @ pbg                                          # kernel vs background, per target inc bin
    BG10, BG1 = n10 * vol, n1 * vol                            # objects per bin

    # active stock geometry
    fA = np.zeros((ns, nb)); iA = np.zeros(ns, int)
    for k, sh in enumerate(S):
        lo = np.clip((sh.h_lo - cfg.bin_lo) / cfg.bin_w, 0, nb - 1e-9); hi = np.clip((sh.h_hi - cfg.bin_lo) / cfg.bin_w, 0, nb - 1e-9)
        if hi - lo < 1e-9:
            fA[k, int(lo)] = 1.0
        else:
            x = np.arange(nb); fA[k] = np.clip(np.minimum(x + 1, hi) - np.maximum(x, lo), 0, None) / (hi - lo)
        iA[k] = min(int(np.degrees(sh.inc) / DINC), NI - 1)
    rbA = np.array([sh.sat.r_bus for sh in S]); reA = np.array([0.5 * (sh.sat.r_bus + sh.sat.r_env) for sh in S])
    BactA = np.array([sh.sat.cd * sh.sat.a_act / sh.sat.mass for sh in S])
    hA = np.array([0.5 * (sh.h_lo + sh.h_hi) for sh in S])

    def target(t_yr):
        if cfg.ramp is None:
            fr = 1.0
        else:
            tt, ff = zip(*cfg.ramp); fr = float(np.interp(t_yr, tt, ff))
        return np.array([sh.n * fr for sh in S])

    NA = np.round(target(0.0)).astype(float)
    o = Pop()
    if cfg.legacy:
        L = cfg.legacy; ni_, nf_ = L["n_intact"], L["n_frag"]

        def alt_s(n):
            u = rng.uniform(size=n)
            h = np.where(u < 0.20, rng.uniform(400e3, 700e3, n),
                         np.where(u < 0.60, rng.normal(880e3, 150e3, n), rng.uniform(1000e3, 2000e3, n)))
            return np.clip(h, 300e3, 2000e3)
        m = np.exp(rng.normal(np.log(900.0), 0.5, ni_))
        o.add(ni_, DER, a=RE + alt_s(ni_), e=rng.uniform(0, 0.02, ni_), inc=np.radians(rng.uniform(60, 100, ni_)),
              B=2.2 * 10.0 / m, mass=m, rbus=1.8, reff=1.8, shell=0)
        lc = (0.1 ** -1.71 + rng.uniform(size=nf_) * (1.0 - 0.1 ** -1.71)) ** (-1 / 1.71)
        am = 10 ** rng.normal(np.log10(0.05 * (lc / 0.1) ** -0.5), 0.3); mf = np.maximum(0.556945 * lc ** 2.0047 / am, 1e-4)
        o.add(nf_, FRAG, a=RE + alt_s(nf_), e=rng.uniform(0, 0.05, nf_), inc=np.radians(rng.uniform(60, 100, nf_)),
              B=2.2 * am, mass=mf, rbus=lc / 2, reff=lc / 2, cat=mf >= mcrit, tcat=0.0)

    ny = int(np.ceil(cfg.years)); spy = max(int(round(YR / cfg.dt)), 1)
    Y = {k: np.zeros(ny) for k in ("NA", "ND", "NF", "NS", "NT", "cat", "cat_exp", "kill", "kill_exp", "f107",
                                   "dv", "man", "ND_lo", "ND_hi", "frag_new", "perf")}
    acc = dict(E_cat_g1=0.0, E_kill_g1=0.0, W_DB=0.0, n_der=0.0, der_yr=0.0, E_cat_tot=0.0, E_kill_tot=0.0,
               E_bg_act=0.0, E_frag_cat=0.0, E_satsat=0.0, E_dbg=0.0, cat_post=0, kill_post=0,
               n_break_w=0.0, life_sum=0.0, life_n=0)
    chan_exp = {}; chan_cnt = {}
    runaway = None; struck = False; frag_g1_n = 0
    g_hold = False; g_post = False; g_log = dict(hold=0, post=0, n=0, Rhat=0.0, Rmax=0.0)
    pend0 = np.zeros(nb); pend1 = np.zeros(nb)
    ninc = NI

    def mom(idx, r, w, bi, ii):
        flat = bi * ninc + ii
        return [np.bincount(flat, w * r ** m, nb * ninc).reshape(nb, ninc) for m in (0, 1, 2)]

    def rate(TK, Q, rows):
        return np.pi * ((TK[2] * Q[0][rows]).sum(1) + 2 * (TK[1] * Q[1][rows]).sum(1) + (TK[0] * Q[2][rows]).sum(1)) * pref[rows]

    for k in range(nsteps):
        t = k * cfg.dt; ty = t / YR; yi = min(int(ty), ny - 1)
        lr, Hh = atm.profile(f107[k])
        n = o.n; al = o.alive[:n]; idx = np.nonzero(al)[0]
        cls = o.cls[idx]

        # ---------------- propagation ----------------
        fr = idx[cls >= DER]
        if len(fr):
            a, e = o.a[fr], o.e[fr]
            hp = np.clip(a * (1 - e) - RE, 100e3, 2100e3)
            rho = np.exp(np.interp(hp, atm.alt, lr)) * cfg.rho_scale
            H = np.interp(hp, atm.alt, Hh)
            z = np.minimum(a * e / H, 500.0)
            i0, i1, i2 = ive(0, z), ive(1, z), ive(2, z)
            nz = np.maximum(1.0 + cfg.drag_sigma * rng.standard_normal(len(fr)), 0.1)
            da = -rho * o.B[fr] * np.sqrt(MU * a) * (i0 + 2 * e * i1) * nz * cfg.dt
            de = -rho * o.B[fr] * np.sqrt(MU / a) * (i1 + 0.5 * e * (i0 + i2)) * nz * cfg.dt
            o.a[fr] = a + da; o.e[fr] = np.clip(e + de, 0.0, 0.9)
            gone = fr[(o.a[fr] * (1 - o.e[fr]) - RE) < cfg.reentry]
            if len(gone):
                dd = gone[o.cls[gone] == DER]
                acc["life_sum"] += np.sum(t - o.born[dd]) / YR; acc["life_n"] += len(dd)
                o.alive[gone] = False
        up = idx[cls == T_UP]
        if len(up):
            o.a[up] += cfg.rate_up * cfg.dt
            arr = up[o.a[up] - RE >= hA[o.shell[up]]]
            if len(arr):
                np.add.at(NA, o.shell[arr], 1.0); o.alive[arr] = False
        dn = idx[cls == T_DN]
        if len(dn):
            o.a[dn] -= cfg.rate_dn * cfg.dt
            o.alive[dn[o.a[dn] - RE < cfg.dn_exit]] = False

        # ---------------- fleet operations ----------------
        if not cfg.legacy:
            tgt = target(ty); new_der = 0
            if cfg.gov is not None:
                G = cfg.gov; Pg = G["P"]; n_ = o.n
                Dn = float(np.sum(o.alive[:n_] & (o.cls[:n_] == DER))); Nn = float(NA.sum())
                tauF = float(np.interp(f107[k], G["tauF"][0], G["tauF"][1])); sb = (S[0].sat.r_bus / 2.0) ** 2
                tm = G.get("tau_mode", "f107")
                if tm == "const": tauF = G["tau0"]                       # no solar input at all: climatological lifetime
                elif tm == "fleet":                                       # inputs formed on board, to the consensus tolerance
                    sg = G.get("noise", 0.05); Nn *= 1 + sg * rng.standard_normal(); Dn *= 1 + sg * rng.standard_normal(); tauF *= 1 + sg * rng.standard_normal()

                def rhat(sf):
                    sa = sb * sf; ad = sb * ((np.sqrt(sf) + 1.0) / 2.0) ** 2
                    bb = Nn * sa * (Pg["b"] + Pg["b1"] * (1 - cfg.eta)) + Pg["b2"] * sb * Dn
                    bd = Pg["d"] * Nn * sa * cfg.p_kill * tauF / G["tau0"]
                    db = Pg["c0"] * sb + tauF * ((1 - cfg.eta) * Pg["g"] * Nn * ad + Pg["h"] * sb * Dn)
                    return bb + bd * db
                r_now = rhat(G["s_post"] if g_post else 1.0)
                if G.get("posture"):
                    if (not g_post) and rhat(1.0) > G["R_hi"]: g_post = True
                    elif g_post and rhat(1.0) < G["R_lo"]: g_post = False
                r_now = rhat(G["s_post"] if g_post else 1.0)
                if G.get("hold"):
                    if (not g_hold) and r_now > G["R_hi"]: g_hold = True
                    elif g_hold and r_now < G["R_lo"]: g_hold = False
                if g_hold: tgt = np.minimum(tgt, NA)
                g_log["n"] += 1; g_log["hold"] += g_hold; g_log["post"] += g_post; g_log["Rhat"] += r_now; g_log["Rmax"] = max(g_log["Rmax"], r_now)
            n_ = o.n; um = o.alive[:n_] & (o.cls[:n_] == T_UP)
            infl_all = np.bincount(o.shell[:n_][um], minlength=ns) if um.any() else np.zeros(ns)
            for s_ in range(ns):
                sat = S[s_].sat; Bd = sat.cd * sat.a_der / sat.mass
                if NA[s_] <= 0 and tgt[s_] <= 0:
                    continue
                nret = min(rng.poisson(NA[s_] * cfg.dt / (cfg.life * YR)), int(NA[s_]))
                nfail = min(rng.poisson(NA[s_] * cfg.fail * cfg.dt / YR), int(NA[s_]) - nret)
                nok = rng.binomial(nret, cfg.pmd) if nret else 0
                nder = nfail + (nret - nok)
                NA[s_] -= nret + nfail
                hh = lambda m: RE + rng.uniform(S[s_].h_lo, S[s_].h_hi, m)
                if nder:
                    o.add(nder, DER, a=hh(nder), inc=S[s_].inc, B=Bd, mass=sat.mass, rbus=sat.r_bus,
                          reff=0.5 * (sat.r_bus + sat.r_env), shell=s_, born=t)
                    new_der += nder
                if nok and cfg.transit:
                    o.add(nok, T_DN, a=hh(nok), inc=S[s_].inc, B=Bd, mass=sat.mass, rbus=sat.r_bus,
                          reff=0.5 * (sat.r_bus + sat.r_env), shell=s_, born=t)
                # replacement launches
                if cfg.transit:
                    need = int(round(tgt[s_] - NA[s_] - infl_all[s_]))
                    if need > 0:
                        o.add(need, T_UP, a=RE + cfg.inj_alt, inc=S[s_].inc, B=Bd, mass=sat.mass, rbus=sat.r_bus,
                              reff=0.5 * (sat.r_bus + sat.r_env), shell=s_, born=t)
                else:
                    NA[s_] = round(tgt[s_])
            # transit failures
            n_ = o.n; tr = np.nonzero(o.alive[:n_] & (o.cls[:n_] <= T_DN))[0]
            if len(tr):
                ff = tr[rng.uniform(size=len(tr)) < cfg.fail * cfg.dt / YR]
                o.cls[ff] = DER; o.born[ff] = t; new_der += len(ff)
            if ty >= cfg.spinup:
                acc["n_der"] += new_der
            # station-keeping dv (fleet mean) and array perforation count
            rhoA = np.exp(np.interp(hA, atm.alt, lr)) * cfg.rho_scale
            if NA.sum() > 0:
                Y["dv"][yi] += np.sum(NA * 0.5 * rhoA * (MU / (RE + hA)) * BactA * cfg.dt) / NA.sum()

        # ---------------- external strike ----------------
        if (not struck) and cfg.strike_year is not None and ty >= cfg.strike_year:
            struck = True; s_ = cfg.strike_shell
            if NA[s_] >= 1:
                NA[s_] -= 1
                frag_g1_n = breakup(o, cfg, rng, rng.uniform(S[s_].h_lo, S[s_].h_hi), S[s_].inc, mref, 1, t, mcrit)

        # ---------------- binning ----------------
        n = o.n; idx = np.nonzero(o.alive[:n])[0]
        cls = o.cls[idx]
        M = rng.uniform(0, 2 * np.pi, len(idx)); e = o.e[idx]
        E = M + e * np.sin(M) + 0.5 * e ** 2 * np.sin(2 * M)
        r = o.a[idx] * (1 - e * np.cos(E))
        bi = np.clip(((r - RE - cfg.bin_lo) // cfg.bin_w).astype(int), 0, nb - 1)
        ii = np.clip((np.degrees(o.inc[idx]) / DINC).astype(int), 0, NI - 1)
        w = o.w[idx]

        def M_(mask, rr, ww=None):
            return mom(idx[mask], rr[mask], (w if ww is None else ww)[mask], bi[mask], ii[mask])

        rb, re_ = o.rbus[idx], o.reff[idx]
        mT, mD, mF, mS = cls <= T_DN, cls == DER, cls == FRAG, cls == SMALL
        trk = o.tcat[idx] <= t
        catc = o.cat[idx]
        avw = np.where(trk, 1 - cfg.eta, 1.0)                 # avoidance weight of each fragment
        g1 = o.gen[idx] == 1

        # active stock moments
        Ab = [np.zeros((nb, ninc)) for _ in range(3)]; Ae = [np.zeros((nb, ninc)) for _ in range(3)]
        for s_ in range(ns):
            if NA[s_] > 0:
                col = NA[s_] * fA[s_]
                pf = np.sqrt(cfg.gov["s_post"]) if (cfg.gov is not None and g_post) else 1.0
                for m in range(3):
                    Ab[m][:, iA[s_]] += col * (rbA[s_] * pf) ** m; Ae[m][:, iA[s_]] += col * (reA[s_] * pf) ** m
        Tb, Te = M_(mT, rb), M_(mT, re_)
        Db, De = M_(mD, rb), M_(mD, re_)
        Fc_all = M_(mF & catc, rb); Fc_av = M_(mF & catc, rb, w * avw)
        Fn_av = M_(mF & ~catc, rb, w * avw); Fn_all = M_(mF & ~catc, rb)
        Sm = M_(mS, rb)
        any_g1 = bool(g1.any())
        if any_g1:
            Fc1_all = M_(mF & catc & g1, rb); Fc1_av = M_(mF & catc & g1, rb, w * avw)
            Fn1_av = M_(mF & ~catc & g1, rb, w * avw); S1 = M_(mS & g1, rb)

        tot_t = Ab[0].sum(1) + Tb[0].sum(1) + Db[0].sum(1)
        rows = np.nonzero(tot_t > 0)[0]
        if len(rows) == 0:
            continue
        K = _KHAT
        AbK = [x[rows] @ K for x in Ab]; AeK = [x[rows] @ K for x in Ae]
        TbK = [x[rows] @ K for x in Tb]; TeK = [x[rows] @ K for x in Te]
        DbK = [x[rows] @ K for x in Db]; DeK = [x[rows] @ K for x in De]
        pr = pref[rows]
        # background: projectile radius ~0 -> sigma = pi r_t^2 ; kernel via KBG
        bgc = lambda T2, N: np.pi * (T2[rows] @ KBG) * N[rows] * pr
        self_dd = np.bincount(bi[mD], 4 * np.pi * re_[mD] ** 2 * K[ii[mD], ii[mD]], nb)[rows] * pr
        lam = {
            "A-Fc": rate(AbK, Fc_av, rows), "T-Fc": rate(TbK, Fc_av, rows), "D-Fc": rate(DbK, Fc_all, rows),
            "A-D": (1 - cfg.eta) * rate(AeK, De, rows), "T-D": (1 - cfg.eta) * rate(TeK, De, rows),
            "D-D": np.maximum(0.5 * (rate(DeK, De, rows) - self_dd), 0.0),
            "A-BG": (1 - cfg.eta) * cfg.bg_fcat * bgc(Ab[2], BG10), "T-BG": (1 - cfg.eta) * cfg.bg_fcat * bgc(Tb[2], BG10),
            "D-BG": cfg.bg_fcat * bgc(Db[2], BG10),
            # kills (non-catastrophic)
            "A-Fn": rate(AbK, Fn_av, rows), "T-Fn": rate(TbK, Fn_av, rows),
            "A-S": rate(AbK, Sm, rows), "T-S": rate(TbK, Sm, rows),
            "A-BGk": bgc(Ab[2], BG1) + (1 - cfg.eta) * (1 - cfg.bg_fcat) * bgc(Ab[2], BG10),
            "T-BGk": bgc(Tb[2], BG1) + (1 - cfg.eta) * (1 - cfg.bg_fcat) * bgc(Tb[2], BG10),
            # ejecta only
            "D-S": rate(DbK, Sm, rows), "D-Fn": rate(DbK, Fn_all, rows), "D-BGs": bgc(Db[2], BG1),
        }
        CAT = ("A-Fc", "T-Fc", "D-Fc", "A-D", "T-D", "D-D", "A-BG", "T-BG", "D-BG")
        KILL = ("A-Fn", "T-Fn", "A-S", "T-S", "A-BGk", "T-BGk")
        post = ty >= cfg.spinup
        if post:
            for c, v in lam.items():
                chan_exp[c] = chan_exp.get(c, 0.0) + v.sum()
            acc["W_DB"] += w_ss * (2 * lam["D-D"].sum() + lam["A-D"].sum() + lam["T-D"].sum()) + lam["D-BG"].sum() + lam["D-Fc"].sum()
            acc["der_yr"] += mD.sum() * cfg.dt / YR
            acc["E_cat_tot"] += sum(lam[c].sum() for c in CAT); acc["E_kill_tot"] += sum(lam[c].sum() for c in KILL)
        Y["cat_exp"][yi] += sum(lam[c].sum() for c in CAT); Y["kill_exp"][yi] += sum(lam[c].sum() for c in KILL)
        if any_g1:
            acc["E_cat_g1"] += (rate(AbK, Fc1_av, rows) + rate(TbK, Fc1_av, rows) + rate(DbK, Fc1_all, rows)).sum()
            acc["E_kill_g1"] += cfg.p_kill * (rate(AbK, Fn1_av, rows) + rate(TbK, Fn1_av, rows) + rate(AbK, S1, rows) + rate(TbK, S1, rows)).sum()
        # avoidance workload (fleet), unmitigated encounters with tracked objects
        if NA.sum() > 0:
            unm = (rate(AeK, De, rows).sum() + bgc(Ab[2], BG10).sum()
                   + rate(AbK, M_(mF & trk, rb), rows).sum())
            Y["man"][yi] += cfg.screen_ratio * unm / NA.sum()

        # ---------------- ejecta (expected-value, pooled) ----------------
        if cfg.ejecta:
            ms = float(np.average(o.mass[idx][mS] ** 0.75, weights=w[mS])) if mS.any() and w[mS].sum() > 0 else cfg.bg_m1 ** 0.75
            mfn = float(np.mean(o.mass[idx][mF & ~catc] ** 0.75)) if (mF & ~catc).any() else 0.05 ** 0.75
            nej0 = ((lam["A-S"] + lam["T-S"] + lam["D-S"]) * yej(ms)
                    + (lam["A-Fn"] + lam["T-Fn"] + lam["D-Fn"]) * yej(mfn)
                    + (lam["A-BGk"] + lam["T-BGk"] + lam["D-BGs"]) * yej(cfg.bg_m1 ** 0.75))
            nej1 = None
            if any_g1:
                nej1 = ((rate(AbK, S1, rows) + rate(TbK, S1, rows) + rate(DbK, S1, rows)) * yej(ms)
                        + (rate(AbK, Fn1_av, rows) + rate(TbK, Fn1_av, rows)) * yej(mfn))
                nej0 = np.maximum(nej0 - nej1, 0.0)
            pend0[rows] += nej0
            if nej1 is not None:
                pend1[rows] += nej1
            if k % cfg.ej_every == 0:
                incw = Ab[0] + Tb[0] + Db[0]
                for pend, g_ in ((pend0, 0), (pend1, 1)):
                    rr = np.nonzero(pend > (1e-3 if g_ == 0 else 1e-7))[0]
                    if len(rr):
                        inc_ = np.radians((np.argmax(incw[rr], axis=1) + 0.5) * DINC)
                        ejecta(o, cfg, rng, hc[rr], inc_, pend[rr], g_, t)
                        pend[rr] = 0.0

        # ---------------- sampled events ----------------
        ncat = 0; nkill = 0
        sat_of = {"A": None, "T": mT, "D": mD}

        def pick_active(b):
            p = NA * fA[:, b]
            if p.sum() <= 0:
                return None
            return int(rng.choice(ns, p=p / p.sum()))

        _grp = {}

        def pick(mask, b, weights=None, key=None):
            key = id(mask) if key is None else key
            if key not in _grp:
                ca = np.nonzero(mask)[0]; ca = ca[np.argsort(bi[ca], kind="stable")]
                _grp[key] = (ca, bi[ca])
            ca, cb = _grp[key]
            lo, hi = np.searchsorted(cb, b, "left"), np.searchsorted(cb, b, "right")
            cand = ca[lo:hi]
            cand = cand[o.alive[idx[cand]]]
            if not len(cand):
                return None
            if weights is not None:
                p = weights[cand]
                if p.sum() <= 0:
                    return None
                return idx[rng.choice(cand, p=p / p.sum())]
            return idx[rng.choice(cand)]

        def pick_many(mask, b, m):
            key = id(mask)
            if key not in _grp:
                ca = np.nonzero(mask)[0]; ca = ca[np.argsort(bi[ca], kind="stable")]
                _grp[key] = (ca, bi[ca])
            ca, cb = _grp[key]
            cand = ca[np.searchsorted(cb, b, "left"):np.searchsorted(cb, b, "right")]
            cand = idx[cand]; cand = cand[o.alive[cand] & (o.cls[cand] <= T_DN)]
            if not len(cand):
                return cand
            return rng.choice(cand, size=min(m, len(cand)), replace=False)

        for c in CAT:
            nev = rng.poisson(np.minimum(lam[c], cfg.max_cat_step))
            for j in np.nonzero(nev)[0]:
                b = rows[j]
                for _ in range(int(nev[j])):
                    tcl, pcl = c.split("-")
                    gen = 0; m_tot = 0.0
                    if tcl == "A":
                        s_ = pick_active(b)
                        if s_ is None:
                            continue
                        inc_, m_t = S[s_].inc, S[s_].sat.mass
                    else:
                        it = pick(sat_of[tcl], b)
                        if it is None:
                            continue
                        inc_, m_t = o.inc[it], o.mass[it]
                    if pcl == "Fc":
                        ip = pick(mF & catc, b, (w * avw) if tcl != "D" else None)
                        if ip is None:
                            continue
                        m_p = o.mass[ip]; gen = int(o.gen[ip]) + 1 if o.gen[ip] > 0 else 0; o.alive[ip] = False
                    elif pcl == "D":
                        ip = pick(mD, b)
                        if ip is None or (tcl == "D" and ip == it):
                            continue
                        m_p = o.mass[ip]; o.alive[ip] = False
                    else:
                        m_p = 5.0
                    if tcl == "A":
                        NA[s_] -= 1
                    else:
                        o.alive[it] = False
                    nf = breakup(o, cfg, rng, hc[b] + rng.uniform(-0.5, 0.5) * cfg.bin_w, inc_, m_t + m_p, gen, t, mcrit)
                    ncat += 1; chan_cnt[c] = chan_cnt.get(c, 0) + (1 if post else 0)
                    Y["frag_new"][yi] += nf
        for c in KILL:
            nev = rng.poisson(lam[c] * cfg.p_kill)
            for j in np.nonzero(nev)[0]:
                b = rows[j]; tcl = c[0]; m = int(nev[j])
                if tcl == "A":
                    p = NA * fA[:, b]
                    if p.sum() <= 0:
                        continue
                    per = rng.multinomial(m, p / p.sum())
                    for s_ in np.nonzero(per)[0]:
                        q = int(min(per[s_], NA[s_]))
                        if q <= 0:
                            continue
                        NA[s_] -= q; sat = S[s_].sat
                        o.add(q, DER, a=RE + hc[b] + rng.uniform(-0.5, 0.5, q) * cfg.bin_w, inc=S[s_].inc,
                              B=sat.cd * sat.a_der / sat.mass, mass=sat.mass, rbus=sat.r_bus,
                              reff=0.5 * (sat.r_bus + sat.r_env), shell=s_, born=t)
                        nkill += q
                        if post:
                            acc["n_der"] += q
                else:
                    hit = pick_many(mT, b, m)
                    o.cls[hit] = DER; o.born[hit] = t
                    nkill += len(hit)
                    if post:
                        acc["n_der"] += len(hit)
        Y["cat"][yi] += ncat; Y["kill"][yi] += nkill
        if post:
            acc["cat_post"] += ncat; acc["kill_post"] += nkill

        # ---------------- bookkeeping ----------------
        if Y["cat"].sum() > cfg.max_cat or o.n > 4000000:
            runaway = ty; break
        if k % spy == spy // 2 or k == nsteps - 1:
            n = o.n; al = o.alive[:n]; c_ = o.cls[:n]
            Y["NA"][yi] = NA.sum(); Y["ND"][yi] = np.sum(al & (c_ == DER)); Y["NF"][yi] = np.sum(al & (c_ == FRAG))
            Y["NS"][yi] = np.sum(o.w[:n][al & (c_ == SMALL)]); Y["NT"][yi] = np.sum(al & (c_ <= T_DN))
            dm = al & (c_ == DER); hd = o.a[:n][dm] - RE
            Y["ND_lo"][yi] = np.sum(hd < 600e3); Y["ND_hi"][yi] = np.sum(hd >= 600e3)
            Y["f107"][yi] = f107[k]
            if Y["NF"][yi] > cfg.max_frag or Y["cat"].sum() > cfg.max_cat:
                runaway = ty; break
    acc["chan_exp"] = chan_exp; acc["chan_cnt"] = chan_cnt
    acc["runaway"] = runaway; acc["frag_g1"] = frag_g1_n; acc["gov"] = g_log
    acc["r_BB"] = acc["E_cat_g1"]; acc["r_BD"] = acc["E_kill_g1"]
    acc["r_DB"] = acc["W_DB"] / acc["n_der"] if acc["n_der"] > 0 else 0.0
    acc["R_eff"] = acc["r_BB"] + acc["r_BD"] * acc["r_DB"]
    acc["tau_der"] = acc["life_sum"] / acc["life_n"] if acc["life_n"] else np.nan
    return dict(Y=Y, acc=acc)
