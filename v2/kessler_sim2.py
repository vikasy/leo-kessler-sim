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
v2.1 (second review round):
  * NASA SBM area-to-mass distributions (bimodal above 11 cm, small-fragment law below 8 cm)
  * Krisko (2011) mass conservation: deposit from small sizes upward, remainder in large pieces
  * encounter speed from the kernel geometry (collision-weighted mean per inclination pair)
  * bus-array contact: intercepted-mass impact on the bus, array owner disabled
  * r_DB counts only derelict-initiated breakups (no derelict-fragment double count)
  * lineage tags through derelicts; generation-interval and progeny records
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
_VREL = np.load(os.path.join(_HERE, "vrel_2deg.npy"))   # collision-weighted mean relative speed / circular speed
DINC = 2.0
NI = _KHAT.shape[0]

T_UP, T_DN, DER, FRAG, SMALL = 0, 1, 2, 3, 4


class SatType:
    def __init__(s, name="starlink", mass=260.0, r_bus=2.0, r_env=2.0,
                 a_act=5.0, a_der=12.5, cd=2.2, sig_arr=1.5):
        s.name, s.mass, s.r_bus, s.r_env = name, mass, r_bus, r_env
        s.a_act, s.a_der, s.cd = a_act, a_der, cd
        s.sig_arr = sig_arr                      # kg/m^2, array areal density (mass a bus intercepts per m^2 of its section)
        s.m_int = sig_arr * np.pi * r_bus ** 2   # array mass swept by the other satellite's bus in a bus-array contact
        s.p_bb = min(1.0, (2 * r_bus) ** 2 / (r_bus + r_env) ** 2)   # share of envelope contacts that are bus-bus


STARLINK = SatType()
# Data-centre class: assumptions bracketed by SpaceX's stated limits
# (< 4,000 kg, < 1,500 m^2 of array); AI1 ~ 2.3-3.3 t, 75 m span, 210 kW.
DATACENTER = SatType("datacenter", mass=2800.0, r_bus=2.6, r_env=17.8,   # bus area 21 m^2 = SpaceX's filed ceiling
                     a_act=100.0, a_der=500.0)
# Starlink V2 Mini class: 800 kg at launch, bus 4.1 m x 2.7 m, two 52.5 m^2 arrays, ~30 m span.
# Lethal radius r_bus is a parameter (bus thickness is not published); envelope from 116 m^2 total area;
# tumbling derelict drag area = mean projected area of bus + two-sided arrays (S/4).
def V2MINI(r_bus=1.2):
    return SatType("v2mini", mass=800.0, r_bus=r_bus, r_env=6.1, a_act=15.0, a_der=59.0)


class Shell:
    def __init__(s, h_lo, h_hi, inc_deg, n, sat=STARLINK, name="", ramp=True):
        s.h_lo, s.h_hi, s.inc, s.n, s.sat, s.name = h_lo * 1e3, h_hi * 1e3, np.radians(inc_deg), n, sat, name
        s.ramp = ramp          # False: population present from t=0 (e.g. an existing fleet)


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
    v_imp = 10e3          # m/s, impact speed when v_mode == "fixed"
    v_mode = "kernel"     # "kernel": collision-weighted mean relative speed of the shell's own inclination
    mc = "krisko"         # fragment mass conservation: "krisko" (deposit upward) | "scale" (v2.0)
    am_model = "sbm"      # area-to-mass: "sbm" (Johnson et al. 2001) | "simple" (v2.0)
    rho_trend = 0.0       # fractional density change per year (secular thermospheric contraction, e.g. -0.003)
    cyc_amp = (60.0, 150.0)   # range of cycle amplitudes added to 68 sfu
    G_MAX = 4             # generations followed individually in the lineage records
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
    max_frag = 300000     # computational stop: tracked fragments
    max_cat_step = 50
    max_cat3 = 600        # sampled catastrophic collisions in the last three years that stop a run (explosive growth)
    screen_ratio = 6.4e4  # manoeuvres per unmitigated collision: 2 s^2 ln(Pc_max/Pc_t)/r^2, s=300 m, Pc_t=3e-7
    legacy = None         # dict for the LEGEND-like benchmark
    gov = None            # shell governor (Part II): dict(P=constants, tauF=[[F...],[tau...]], R_hi, R_lo, hold, posture, s_post)


class Pop:
    F = ("a", "e", "inc", "B", "mass", "rbus", "reff", "w", "tcat", "born", "tpar")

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


def f107_series(rng, years, dt, amp=(60.0, 150.0), with_phase=False):
    """Synthetic 11-yr cycles: F10.7 = 68 + A_c * shape(phase); cycle amplitudes
    drawn U(amp) (default smoothed maxima 128-218 sfu), random initial phase."""
    t = np.arange(int(years * YR / dt) + 2) * dt / YR
    ph0 = rng.uniform(0, 11.0); amps = rng.uniform(amp[0], amp[1], int(years / 11) + 3)
    tt = t + ph0; c = (tt // 11.0).astype(int); ph = (tt % 11.0) / 11.0
    f = 68.0 + amps[c] * np.sin(np.pi * ph ** 0.8) ** 2
    return (f, ph) if with_phase else f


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


def _am_simple(lc, rng):
    return 10 ** rng.normal(np.log10(0.05 * (lc / 0.1) ** -0.5), 0.3)


def _am_small(lam, rng):
    """SBM area-to-mass for Lc < 8 cm (all objects): log10(A/m) ~ N(mu, sigma)."""
    mu = np.where(lam <= -1.75, -0.3, np.where(lam < -1.25, -0.3 - 1.4 * (lam + 1.75), -1.0))
    sg = np.where(lam <= -3.5, 0.2, 0.2 + 0.1333 * (lam + 3.5))
    return mu + sg * rng.standard_normal(lam.shape)


def _am_sc(lam, rng):
    """SBM area-to-mass for spacecraft fragments with Lc > 11 cm: bimodal in log10(A/m)."""
    al = np.where(lam <= -1.95, 0.0, np.where(lam < 0.55, 0.3 + 0.4 * (lam + 1.2), 1.0))
    m1 = np.where(lam <= -1.1, -0.6, np.where(lam < 0.0, -0.6 - 0.318 * (lam + 1.1), -0.95))
    s1 = np.where(lam <= -1.3, 0.1, np.where(lam < -0.3, 0.1 + 0.2 * (lam + 1.3), 0.3))
    m2 = np.where(lam <= -0.7, -1.2, np.where(lam < -0.1, -1.2 - 1.333 * (lam + 0.7), -2.0))
    s2 = np.where(lam <= -0.5, 0.5, np.where(lam < -0.3, 0.5 - (lam + 0.5), 0.3))
    pick1 = rng.uniform(size=lam.shape) < al
    return np.where(pick1, m1 + s1 * rng.standard_normal(lam.shape), m2 + s2 * rng.standard_normal(lam.shape))


def sbm_am(lc, rng, model="sbm"):
    """Area-to-mass ratio [m^2/kg] for characteristic lengths lc [m] (Johnson et al. 2001)."""
    lc = np.asarray(lc, float)
    if model == "simple":
        return _am_simple(lc, rng)
    lam = np.log10(lc)
    xs, xl = _am_small(lam, rng), _am_sc(lam, rng)
    # bridge 8-11 cm: choose the large-object law with probability rising linearly in log Lc
    w = np.clip((lam - np.log10(0.08)) / (np.log10(0.11) - np.log10(0.08)), 0.0, 1.0)
    use_l = rng.uniform(size=lc.shape) < w
    return 10 ** np.where(use_l, xl, xs)


def sbm_area(lc):
    return np.where(lc < 0.00167, 0.540424 * lc ** 2, 0.556945 * lc ** 2.0047077)


def _kick(rng, am, a0, inc, n):
    v0 = np.sqrt(MU / a0)
    dv = np.minimum(10 ** rng.normal(0.9 * np.log10(am) + 2.9, 0.4), 1500.0)
    th = np.arccos(rng.uniform(-1, 1, n)); ph = rng.uniform(0, 2 * np.pi, n)
    dvr, dvs, dvw = dv * np.sin(th) * np.cos(ph), dv * np.sin(th) * np.sin(ph), dv * np.cos(th)
    vs = v0 + dvs; v2 = dvr ** 2 + vs ** 2 + dvw ** 2
    an = np.clip(1.0 / np.maximum(2.0 / a0 - v2 / MU, 1e-12), RE + 120e3, RE + 4000e3)
    e2 = np.clip(1.0 - a0 ** 2 * (vs ** 2 + dvw ** 2) / (MU * an), 0.0, 0.9)
    return an, np.sqrt(e2), np.clip(np.abs(inc + np.arctan2(dvw, vs)), 0, np.pi)


def breakup(o, cfg, rng, alt, inc, m_tot, gen, t, mcrit, tpar=None):
    """NASA SBM catastrophic breakup with catalogue latency.
    Mass conservation follows Krisko (2011): fragments are deposited from the smallest size
    upward along the power law; deposition stops when the parent mass is reached, and any
    remainder is placed in two to eight large fragments."""
    a0 = RE + alt
    n_tr = int(cfg.sbm_scale * 0.1 * m_tot ** 0.75 * 0.1 ** -1.71)
    n_sm = int(cfg.sbm_scale * 0.1 * m_tot ** 0.75 * 0.01 ** -1.71) - n_tr
    tp = t if tpar is None else tpar
    # small (1-10 cm) super-particles
    groups = []
    if n_sm > 0:
        n_mod = min(cfg.n_small_super, n_sm)
        q = rng.uniform(size=n_mod)
        lc = (0.01 ** -1.71 + q * (0.1 ** -1.71 - 0.01 ** -1.71)) ** (-1 / 1.71)
        am = sbm_am(lc, rng, cfg.am_model); mass = np.maximum(sbm_area(lc) / am, 1e-6)
        groups.append([lc, am, mass, np.full(n_mod, n_sm / n_mod), SMALL])
    if n_tr > 0:
        q = rng.uniform(size=n_tr)
        lc = (0.1 ** -1.71 + q * (1.0 ** -1.71 - 0.1 ** -1.71)) ** (-1 / 1.71)
        am = sbm_am(lc, rng, cfg.am_model); mass = np.maximum(sbm_area(lc) / am, 1e-5)
        groups.append([lc, am, mass, np.ones(n_tr), FRAG])
    if cfg.mc == "scale":
        tot = sum((g[2] * g[3]).sum() for g in groups)
        sc = min(1.0, m_tot / tot) if tot > 0 else 1.0
        for g in groups:
            g[2] = g[2] * sc
    else:
        used = sum((g[2] * g[3]).sum() for g in groups if g[4] == SMALL)
        for g in groups:
            if g[4] != FRAG:
                continue
            order = np.argsort(g[0]); cm = used + np.cumsum(g[2][order])
            keep = order[cm <= m_tot]
            used = used + g[2][keep].sum()
            for j in range(4):
                g[j] = g[j][keep]
        rem = m_tot - used
        if rem > 0.02 * m_tot:                                    # remainder in a few large pieces
            k = int(rng.integers(2, 9)); mk = rem * rng.dirichlet(np.ones(k))
            amk = sbm_am(np.full(k, 1.0), rng, cfg.am_model)
            lck = (mk * amk / 0.556945) ** (1 / 2.0047077)
            groups.append([lck, amk, mk, np.ones(k), FRAG])
    n_kept = 0
    for lc, am, mass, w, cls in groups:
        n = len(lc)
        if n == 0:
            continue
        an, en, inn = _kick(rng, am, a0, inc, n)
        o.add(n, cls, a=an, e=en, inc=inn, B=2.2 * am, mass=mass, rbus=lc / 2, reff=lc / 2, w=w, gen=gen,
              tcat=t + rng.exponential(cfg.tau_cat * 86400.0, n), born=t, tpar=tp, cat=mass >= mcrit)
        if cls == FRAG:
            n_kept += n
    return n_kept


def ejecta(o, cfg, rng, alts, incs, n_real, gen, t, n_mod=2, tpar=None):
    """Cratering ejecta (1-10 cm) from non-catastrophic hits, pooled per altitude bin."""
    m = len(alts) * n_mod
    if m == 0:
        return
    a0 = np.repeat(RE + alts, n_mod); inc = np.repeat(incs, n_mod)
    q = rng.uniform(size=m)
    lc = (0.01 ** -1.71 + q * (0.1 ** -1.71 - 0.01 ** -1.71)) ** (-1 / 1.71)
    am = sbm_am(lc, rng, cfg.am_model)
    an, en, inn = _kick(rng, am, a0, inc, m)
    o.add(m, SMALL, a=an, e=en, inc=inn, B=2.2 * am, mass=np.maximum(sbm_area(lc) / am, 1e-6), rbus=lc / 2, reff=lc / 2,
          w=np.repeat(n_real, n_mod) / n_mod, gen=gen, tcat=t, born=t, tpar=(t if tpar is None else tpar))


def run(cfg, seed):
    rng = np.random.default_rng(seed)
    S = cfg.shells; ns = len(S)
    sat0 = S[0].sat
    mref = sat0.mass + cfg.imp_mass

    def vself(inc, alt):
        """Encounter speed for lethality and cratering: collision-weighted mean relative speed
        between objects of this inclination (kernel geometry), or a fixed value."""
        if cfg.v_mode == "fixed":
            return cfg.v_imp
        ib = min(int(np.degrees(inc) / DINC), NI - 1)
        return _VREL[ib, ib] * np.sqrt(MU / (RE + alt))

    def mcrit_at(inc, alt):
        return 8e4 * sat0.mass / vself(inc, alt) ** 2         # 40 J/g on the satellite mass
    mcrit = mcrit_at(S[0].inc, 0.5 * (S[0].h_lo + S[0].h_hi))
    # sat-sat breakup weight in strike-equivalents; envelope contacts split into bus-bus and bus-array
    w_bb = (2 * sat0.mass / mref) ** 0.75
    w_ba = ((sat0.mass + sat0.m_int) / mref) ** 0.75
    w_ss = sat0.p_bb * w_bb + (1 - sat0.p_bb) * w_ba
    yej = lambda m75, v: 0.1 * m75 * ((v / 1e3) ** 2) ** 0.75 * (0.01 ** -1.71 - 0.1 ** -1.71)   # m75 = E[m_p^0.75]

    edges = np.arange(cfg.bin_lo, cfg.bin_hi + cfg.bin_w, cfg.bin_w); nb = len(edges) - 1
    hc = 0.5 * (edges[:-1] + edges[1:]); rc = RE + hc
    pref = np.sqrt(MU / rc) * cfg.dt / (4 * np.pi * rc ** 2 * cfg.bin_w)
    atm = Atmos()
    nsteps = int(cfg.years * YR / cfg.dt)
    if cfg.solar == "cycle":
        f107, cph = f107_series(rng, cfg.years, cfg.dt, cfg.cyc_amp, with_phase=True)
    else:
        f107 = np.full(nsteps + 2, cfg.f107_static); cph = np.zeros(nsteps + 2)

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
        return np.array([sh.n * (fr if sh.ramp else 1.0) for sh in S])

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
        am = sbm_am(lc, rng, cfg.am_model); mf = np.maximum(sbm_area(lc) / am, 1e-4)
        o.add(nf_, FRAG, a=RE + alt_s(nf_), e=rng.uniform(0, 0.05, nf_), inc=np.radians(rng.uniform(60, 100, nf_)),
              B=2.2 * am, mass=mf, rbus=lc / 2, reff=lc / 2, cat=mf >= mcrit, tcat=0.0)

    ny = int(np.ceil(cfg.years)); spy = max(int(round(YR / cfg.dt)), 1)
    Y = {k: np.zeros(ny) for k in ("NA", "ND", "NF", "NS", "NT", "cat", "cat_exp", "kill", "kill_exp", "f107",
                                   "dv", "man", "ND_lo", "ND_hi", "frag_new", "perf", "cat_lo", "NA_main")}
    acc = dict(E_cat_g1=0.0, E_kill_g1=0.0, W_DB=0.0, n_der=0.0, der_yr=0.0, E_cat_tot=0.0, E_kill_tot=0.0,
               E_bg_act=0.0, E_frag_cat=0.0, E_satsat=0.0, E_dbg=0.0, cat_post=0, kill_post=0,
               n_break_w=0.0, life_sum=0.0, life_n=0, W_DFc=0.0)
    GM = cfg.G_MAX
    lin_w = np.zeros(GM + 2); lin_n = np.zeros(GM + 2, int)    # sampled lineage breakups by generation (weighted / count)
    lin_ev = []                                                 # (generation, t_yr, t_parent_yr, weight, alt_km) per lineage breakup
    E_cat_g = np.zeros(GM + 1); E_kill_g = np.zeros(GM + 1)     # expected offspring of each generation's debris
    g1_cat_t = np.zeros(ny); g1_kill_t = np.zeros(ny)           # expected gen-1 offspring by calendar year
    der_age = []                                                # derelict age [yr] at derelict-involved breakups
    t_strike = None
    chan_exp = {}; chan_cnt = {}
    runaway = None; struck = False; frag_g1_n = 0
    g_hold = False; g_post = False; g_log = dict(hold=0, post=0, n=0, Rhat=0.0, Rmax=0.0)
    pend = np.zeros((GM + 1, nb)); pend_tp = np.zeros(GM + 1)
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
            rho = np.exp(np.interp(hp, atm.alt, lr)) * cfg.rho_scale * max(1.0 + cfg.rho_trend * ty, 0.2)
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
            rhoA = np.exp(np.interp(hA, atm.alt, lr)) * cfg.rho_scale * max(1.0 + cfg.rho_trend * ty, 0.2)
            if NA.sum() > 0:
                Y["dv"][yi] += np.sum(NA * 0.5 * rhoA * (MU / (RE + hA)) * BactA * cfg.dt) / NA.sum()

        # ---------------- external strike ----------------
        if (not struck) and cfg.strike_year is not None and ty >= cfg.strike_year:
            struck = True; s_ = cfg.strike_shell
            if NA[s_] >= 1:
                NA[s_] -= 1; t_strike = t
                acc["f107_strike"] = float(f107[k]); acc["phase_strike"] = float(cph[k])
                acc["f107_post5"] = float(np.mean(f107[k:k + int(5 * YR / cfg.dt)]))
                hs = rng.uniform(S[s_].h_lo, S[s_].h_hi)
                frag_g1_n = breakup(o, cfg, rng, hs, S[s_].inc, mref, 1, t, mcrit_at(S[s_].inc, hs), tpar=t)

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
        gen_i = o.gen[idx]
        gl = [g for g in range(1, GM + 1) if np.any(gen_i == g)]          # lineage generations present
        TP = {g: float(np.mean(o.tpar[idx][gen_i == g])) for g in gl}    # parent-breakup time of each generation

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
        PG = {}
        for g in gl:
            mg = gen_i == g
            PG[g] = dict(Fc_all=M_(mF & catc & mg, rb), Fc_av=M_(mF & catc & mg, rb, w * avw),
                         Fn_av=M_(mF & ~catc & mg, rb, w * avw), Fn_all=M_(mF & ~catc & mg, rb), S=M_(mS & mg, rb))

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
        LINK = ("A-Fn", "T-Fn", "A-S", "T-S")
        post = ty >= cfg.spinup
        if post:
            for c, v in lam.items():
                chan_exp[c] = chan_exp.get(c, 0.0) + v.sum()
            # derelict-initiated breakups only (a derelict struck by a fragment belongs to the fragment's parent)
            acc["W_DB"] += w_ss * (2 * lam["D-D"].sum() + lam["A-D"].sum() + lam["T-D"].sum()) + lam["D-BG"].sum()
            acc["W_DFc"] += lam["D-Fc"].sum()
            # derelicts made by derelicts: a derelict's bus striking an active or transit satellite's array
            acc["W_DD"] = acc.get("W_DD", 0.0) + (1 - sat0.p_bb) * 0.5 * (lam["A-D"].sum() + lam["T-D"].sum())
            acc["der_yr"] += mD.sum() * cfg.dt / YR
            acc["E_cat_tot"] += sum(lam[c].sum() for c in CAT); acc["E_kill_tot"] += sum(lam[c].sum() for c in KILL)
        Y["cat_exp"][yi] += sum(lam[c].sum() for c in CAT); Y["kill_exp"][yi] += sum(lam[c].sum() for c in KILL)
        LG = {}
        for g in gl:
            P = PG[g]
            LG[g] = {"A-Fc": rate(AbK, P["Fc_av"], rows), "T-Fc": rate(TbK, P["Fc_av"], rows), "D-Fc": rate(DbK, P["Fc_all"], rows),
                     "A-Fn": rate(AbK, P["Fn_av"], rows), "T-Fn": rate(TbK, P["Fn_av"], rows),
                     "A-S": rate(AbK, P["S"], rows), "T-S": rate(TbK, P["S"], rows),
                     "D-S": rate(DbK, P["S"], rows), "D-Fn": rate(DbK, P["Fn_all"], rows)}
        for g in gl:
            Lg = LG[g]
            E_cat_g[g] += float((Lg["A-Fc"] + Lg["T-Fc"] + Lg["D-Fc"]).sum())
            E_kill_g[g] += float(cfg.p_kill * (Lg["A-Fn"] + Lg["T-Fn"] + Lg["A-S"] + Lg["T-S"]).sum())
        if 1 in LG:
            L1 = LG[1]
            ec = float((L1["A-Fc"] + L1["T-Fc"] + L1["D-Fc"]).sum())
            ek = float(cfg.p_kill * (L1["A-Fn"] + L1["T-Fn"] + L1["A-S"] + L1["T-S"]).sum())
            acc["E_cat_g1"] += ec; acc["E_kill_g1"] += ek
            g1_cat_t[yi] += ec; g1_kill_t[yi] += ek
        # avoidance workload (fleet), unmitigated encounters with tracked objects
        if NA.sum() > 0:
            unm = (rate(AeK, De, rows).sum() + bgc(Ab[2], BG10).sum()
                   + rate(AbK, M_(mF & trk, rb), rows).sum())
            Y["man"][yi] += cfg.screen_ratio * unm / NA.sum()

        # ---------------- ejecta (expected-value, pooled) ----------------
        incw = Ab[0] + Tb[0] + Db[0]
        if cfg.ejecta:
            ms = float(np.average(o.mass[idx][mS] ** 0.75, weights=w[mS])) if mS.any() and w[mS].sum() > 0 else cfg.bg_m1 ** 0.75
            mfn = float(np.mean(o.mass[idx][mF & ~catc] ** 0.75)) if (mF & ~catc).any() else 0.05 ** 0.75
            if cfg.v_mode == "fixed":
                vrow = np.full(len(rows), cfg.v_imp)
            else:
                idom = np.argmax(incw[rows], axis=1); vrow = _VREL[idom, idom] * np.sqrt(MU / rc[rows])
            nej_all = ((lam["A-S"] + lam["T-S"] + lam["D-S"]) * yej(ms, vrow)
                       + (lam["A-Fn"] + lam["T-Fn"] + lam["D-Fn"]) * yej(mfn, vrow)
                       + (lam["A-BGk"] + lam["T-BGk"] + lam["D-BGs"]) * yej(cfg.bg_m1 ** 0.75, vrow))
            lin_part = np.zeros(len(rows))
            for g in gl:
                P = LG[g]
                ng = (P["A-S"] + P["T-S"] + P["D-S"]) * yej(ms, vrow) + (P["A-Fn"] + P["T-Fn"] + P["D-Fn"]) * yej(mfn, vrow)
                pend[g, rows] += ng; lin_part += ng; pend_tp[g] = TP[g]
            pend[0, rows] += np.maximum(nej_all - lin_part, 0.0)
            if k % cfg.ej_every == 0:
                for g_ in range(GM + 1):
                    rr = np.nonzero(pend[g_] > (1e-3 if g_ == 0 else 1e-7))[0]
                    if len(rr):
                        inc_ = np.radians((np.argmax(incw[rr], axis=1) + 0.5) * DINC)
                        ejecta(o, cfg, rng, hc[rr], inc_, pend[g_, rr], g_, t, tpar=(pend_tp[g_] if g_ else t))
                        pend[g_, rr] = 0.0

        # ---------------- sampled events ----------------
        ncat = 0; nkill = 0; ncat_lo = 0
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

        def sat_obj(j):
            s0 = int(o.shell[j])
            return S[s0].sat if 0 <= s0 < ns else sat0

        def disable_active(s_, b, q, g, tp):
            """q active satellites of shell s_ in bin b become derelicts (lineage generation g)."""
            sat = S[s_].sat
            o.add(q, DER, a=RE + hc[b] + rng.uniform(-0.5, 0.5, q) * cfg.bin_w, inc=S[s_].inc,
                  B=sat.cd * sat.a_der / sat.mass, mass=sat.mass, rbus=sat.r_bus,
                  reff=0.5 * (sat.r_bus + sat.r_env), shell=s_, born=t, gen=g, tpar=tp)

        for c in CAT:
            nev = rng.poisson(np.minimum(lam[c], cfg.max_cat_step))
            for j in np.nonzero(nev)[0]:
                b = rows[j]
                for _ in range(int(nev[j])):
                    tcl, pcl = c.split("-")
                    gp = gt = 0; tpp = tpt = t; it = ip = None; s_ = None
                    if tcl == "A":
                        s_ = pick_active(b)
                        if s_ is None:
                            continue
                        inc_, m_t, sat_t = S[s_].inc, S[s_].sat.mass, S[s_].sat
                    else:
                        it = pick(sat_of[tcl], b)
                        if it is None:
                            continue
                        inc_, m_t, sat_t = o.inc[it], o.mass[it], sat_obj(it)
                        gt, tpt = int(o.gen[it]), float(o.tpar[it])
                    sat_p = None
                    if pcl == "Fc":
                        ip = pick(mF & catc, b, (w * avw) if tcl != "D" else None)
                        if ip is None:
                            continue
                        m_p = o.mass[ip]; gp, tpp = int(o.gen[ip]), float(o.tpar[ip])
                    elif pcl == "D":
                        ip = pick(mD, b)
                        if ip is None or (tcl == "D" and ip == it):
                            continue
                        m_p = o.mass[ip]; gp, tpp = int(o.gen[ip]), float(o.tpar[ip]); sat_p = sat_obj(ip)
                        if len(der_age) < 20000:
                            der_age.append((t - o.born[ip]) / YR)
                    else:
                        m_p = 5.0
                    # single-parent attribution: the projectile if it is in a lineage, else the target
                    if gp > 0:
                        gpar, tpar_ = gp, tpp
                    elif gt > 0:
                        gpar, tpar_ = gt, tpt
                    else:
                        gpar, tpar_ = 0, t
                    gnew = gpar + 1 if gpar > 0 else 0
                    alt_b = hc[b] + rng.uniform(-0.5, 0.5) * cfg.bin_w
                    vb = vself(inc_, alt_b)
                    # envelope contacts between satellites: bus-bus, or one bus through the other's array
                    if pcl == "D" and sat_p is not None:
                        rbt, rbp = sat_t.r_bus, sat_p.r_bus
                        ret, rep_ = 0.5 * (sat_t.r_bus + sat_t.r_env), 0.5 * (sat_p.r_bus + sat_p.r_env)
                        pbb = min(1.0, (rbt + rbp) ** 2 / (ret + rep_) ** 2)
                    else:
                        pbb = 1.0
                    if ip is not None:
                        o.alive[ip] = False
                    if tcl == "A":
                        NA[s_] -= 1
                    else:
                        o.alive[it] = False
                    if rng.uniform() < pbb:
                        m_tot = m_t + m_p
                        nf = breakup(o, cfg, rng, alt_b, inc_, m_tot, gnew, t, mcrit_at(inc_, alt_b))
                    else:
                        bus_is_t = rng.uniform() < 0.5
                        m_b = m_t if bus_is_t else m_p
                        sat_arr = sat_p if bus_is_t else sat_t
                        sat_bus = sat_t if bus_is_t else sat_p
                        m_int = sat_arr.sig_arr * np.pi * sat_bus.r_bus ** 2
                        # the array side is disabled and stays (or becomes) a derelict
                        if bus_is_t:
                            o.alive[ip] = True                                   # derelict projectile survives as a derelict
                        else:
                            if tcl == "A":
                                disable_active(s_, b, 1, gp, tpp)                # active satellite -> derelict (child of the derelict)
                            else:
                                if o.cls[it] != DER:
                                    o.born[it] = t
                                o.alive[it] = True; o.cls[it] = DER
                                if gp > 0:
                                    o.gen[it] = gp; o.tpar[it] = tpp
                        if 0.5 * m_int * vb ** 2 >= 8e4 * m_b:                   # 40 J/g on the bus side
                            m_tot = m_b + m_int
                            g_b = (gt if bus_is_t else gp)
                            gnew = (g_b + 1) if g_b > 0 else (gpar + 1 if gpar > 0 else 0)
                            nf = breakup(o, cfg, rng, alt_b, inc_, m_tot, gnew, t, mcrit_at(inc_, alt_b))
                        else:
                            m_tot = 0.0; nf = 0                                  # cratering only: bus side disabled
                            if bus_is_t and tcl == "A":
                                disable_active(s_, b, 1, gp, tpp)
                            elif bus_is_t:
                                if o.cls[it] != DER:
                                    o.born[it] = t
                                o.alive[it] = True; o.cls[it] = DER
                            else:
                                o.alive[ip] = True
                    if m_tot <= 0:
                        continue
                    wbr = (m_tot / mref) ** 0.75
                    if gnew >= 2:
                        lin_w[min(gnew, GM + 1)] += wbr; lin_n[min(gnew, GM + 1)] += 1
                        if len(lin_ev) < 20000:
                            lin_ev.append((gnew, ty, tpar_ / YR, wbr, alt_b / 1e3))
                    ncat += 1; chan_cnt[c] = chan_cnt.get(c, 0) + (1 if post else 0)
                    if hc[b] < 600e3:
                        ncat_lo += 1
                    Y["frag_new"][yi] += nf
        for c in KILL:
            nev = rng.poisson(lam[c] * cfg.p_kill)
            for j in np.nonzero(nev)[0]:
                b = rows[j]; tcl = c[0]; m = int(nev[j])
                if c in LINK and gl:
                    pg = np.array([LG[g][c][j] for g in gl]) / max(lam[c][j], 1e-300)
                    pg = np.clip(pg, 0, 1); p0 = max(0.0, 1.0 - pg.sum())
                    cnt = rng.multinomial(m, np.concatenate([[p0], pg]) / (p0 + pg.sum()))
                    split = [(0, int(cnt[0]), t)] + [(g, int(cnt[i + 1]), TP[g]) for i, g in enumerate(gl)]
                else:
                    split = [(0, m, t)]
                for g, mg, tp in split:
                    if mg <= 0:
                        continue
                    if tcl == "A":
                        p = NA * fA[:, b]
                        if p.sum() <= 0:
                            continue
                        per = rng.multinomial(mg, p / p.sum())
                        for s_ in np.nonzero(per)[0]:
                            q = int(min(per[s_], NA[s_]))
                            if q <= 0:
                                continue
                            NA[s_] -= q
                            disable_active(s_, b, q, g, tp)
                            nkill += q
                            if post:
                                acc["n_der"] += q
                    else:
                        hit = pick_many(mT, b, mg)
                        o.cls[hit] = DER; o.born[hit] = t; o.gen[hit] = g; o.tpar[hit] = tp
                        nkill += len(hit)
                        if post:
                            acc["n_der"] += len(hit)
        Y["cat"][yi] += ncat; Y["kill"][yi] += nkill; Y["cat_lo"][yi] += ncat_lo
        if post:
            acc["cat_post"] += ncat; acc["kill_post"] += nkill

        # ---------------- bookkeeping ----------------
        recent = Y["cat"][max(0, yi - 2):yi + 1].sum()
        if recent > cfg.max_cat3 or o.n > 4000000:
            runaway = ty; acc["stop"] = "rate" if recent > cfg.max_cat3 else "objects"; break
        if k % spy == spy // 2 or k == nsteps - 1:
            n = o.n; al = o.alive[:n]; c_ = o.cls[:n]
            Y["NA_main"][yi] = sum(NA[s0] for s0 in range(ns) if S[s0].ramp)
            Y["NA"][yi] = NA.sum(); Y["ND"][yi] = np.sum(al & (c_ == DER)); Y["NF"][yi] = np.sum(al & (c_ == FRAG))
            Y["NS"][yi] = np.sum(o.w[:n][al & (c_ == SMALL)]); Y["NT"][yi] = np.sum(al & (c_ <= T_DN))
            dm = al & (c_ == DER); hd = o.a[:n][dm] - RE
            Y["ND_lo"][yi] = np.sum(hd < 600e3); Y["ND_hi"][yi] = np.sum(hd >= 600e3)
            Y["f107"][yi] = f107[k]
            if Y["NF"][yi] > cfg.max_frag:
                runaway = ty; acc["stop"] = "fragments"; break
    acc["chan_exp"] = chan_exp; acc["chan_cnt"] = chan_cnt
    acc["runaway"] = runaway; acc["frag_g1"] = frag_g1_n; acc["gov"] = g_log
    acc["r_BB"] = acc["E_cat_g1"]; acc["r_BD"] = acc["E_kill_g1"]
    acc["r_DB"] = acc["W_DB"] / acc["n_der"] if acc["n_der"] > 0 else 0.0
    acc["r_DB_v20"] = (acc["W_DB"] + acc["W_DFc"]) / acc["n_der"] if acc["n_der"] > 0 else 0.0
    acc["r_DD"] = acc.get("W_DD", 0.0) / acc["n_der"] if acc["n_der"] > 0 else 0.0
    # type reproduction number for breakups, K = [[r_BB, r_BD], [r_DB, r_DD]]
    acc["R_eff"] = acc["r_BB"] + acc["r_BD"] * acc["r_DB"] / max(1.0 - acc["r_DD"], 1e-6)
    lin_w[1] = 1.0 if t_strike is not None else 0.0; lin_n[1] = 1 if t_strike is not None else 0
    acc["lin_w"] = lin_w.tolist(); acc["lin_n"] = lin_n.tolist(); acc["lin_ev"] = lin_ev
    acc["E_cat_g"] = E_cat_g.tolist(); acc["E_kill_g"] = E_kill_g.tolist()
    acc["t_strike"] = None if t_strike is None else t_strike / YR
    acc["g1_cat_t"] = g1_cat_t.tolist(); acc["g1_kill_t"] = g1_kill_t.tolist()
    acc["der_age"] = der_age[:5000]
    acc["tau_der"] = acc["life_sum"] / acc["life_n"] if acc["life_n"] else np.nan
    return dict(Y=Y, acc=acc)
