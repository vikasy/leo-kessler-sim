import cProfile, pstats, kessler_sim2 as ks
cfg = ks.Cfg(); cfg.shells = [ks.Shell(550, 551, 53, 10000)]; cfg.years = 6; cfg.strike_year = 2; cfg.spinup = 1; cfg.dt=10*86400.0
cProfile.run("r = ks.run(cfg, 1)", "p.out")
pstats.Stats("p.out").sort_stats("cumtime").print_stats(18)
