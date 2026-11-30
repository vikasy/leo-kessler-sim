"""Build a global-mean NRLMSIS 2.x density table rho(h, F10.7) for the simulator.
Averages over latitude (area-weighted), local time, and season; Ap = 9."""
import numpy as np, pymsis
F = np.array([65, 75, 90, 110, 130, 150, 175, 200, 230, 260.])
alts = np.arange(150., 2101., 10.)
lats = np.arange(-80, 81, 20.); wl = np.cos(np.radians(lats)); wl /= wl.sum()
lons = np.arange(0, 360, 45.)
dates = np.array(['2010-03-21T12:00', '2010-06-21T12:00', '2010-09-22T12:00', '2010-12-21T12:00'], dtype='datetime64')
tab = np.zeros((len(F), len(alts)))
for i, f in enumerate(F):
    acc = np.zeros(len(alts))
    for d in dates:
        out = pymsis.calculate(d, lons, lats, alts, f107s=f, f107as=f, aps=[[9.]*7])
        rho = np.squeeze(out)[..., 0]            # (lon, lat, alt) total mass density kg/m3
        acc += (rho.mean(axis=0) * wl[:, None]).sum(axis=0)
    tab[i] = acc / len(dates)
np.savez("atmos_msis.npz", F=F, alt_km=alts, rho=tab)
for h in (400, 550, 600, 700, 800, 1000, 1500):
    j = np.argmin(abs(alts - h)); print(h, " ".join(f"{tab[i, j]:.2e}" for i in (0, 3, 5, 7, 9)))
