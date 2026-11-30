"""Holiday week check: are Thanksgiving week, the week before it and Christmas week goofier than normal weeks,
for Vegas and for Gridline?
Usage: python3 -I holiday_test.py GRIDLINE_DIR      (run after run_all.sh so backtest_games_final.csv exists)"""
import sys, os, datetime as dt, numpy as np, pandas as pd

W = sys.argv[1]; D = os.path.join(W, "data")
REPS = 10000; rng = np.random.default_rng(7)

allg = pd.read_csv(os.path.join(D, "games.csv"), low_memory=False)
allg = allg[(allg.game_type == "REG") & (allg.season >= 2015)].copy()
allg["gameday"] = pd.to_datetime(allg.gameday)


def thanksgiving(y):
    d = dt.date(y, 11, 1)
    return pd.Timestamp(d + dt.timedelta(days=(3 - d.weekday()) % 7 + 21))   # 4th Thursday of November


# holiday weeks come from the full schedule, so this season's weeks are tagged before they are played
TGW, XMW = {}, {}
for s, x in allg.groupby("season"):
    tg = x[x.gameday == thanksgiving(s)]
    if len(tg): TGW[s] = int(tg.week.min())
    xmas = pd.Timestamp(s, 12, 25)
    wk = x.groupby("week").gameday.median()
    if wk.max() >= xmas - pd.Timedelta(days=4): XMW[s] = int((wk - xmas).abs().idxmin())

g = allg[allg.result.notna() & allg.spread_line.notna() & allg.total_line.notna()].copy()


def tag(df):
    tgw = df.season.map(TGW); xmw = df.season.map(XMW)
    df["grp"] = np.select(
        [df.week == tgw, df.week == tgw - 1, df.week == xmw, df.week.between(2, 16)],
        ["Thanksgiving week", "Week before Thanksgiving", "Christmas week", "Normal weeks (2-16)"], "Other (week 1, 17, 18)")
    df["tg_day"] = df.gameday == df.season.map(thanksgiving)
    return df


g = tag(g)
g["s_miss"] = (g.result - g.spread_line).abs()          # how far the final margin landed from the spread
g["t_miss"] = (g.total - g.total_line).abs()
g["wild"] = g.s_miss >= 14                               # "goofy" game: missed the spread by two scores
line = g.spread_line; res = g.result
g["dog_won"] = np.where(line == 0, np.nan, ((line > 0) & (res < 0)) | ((line < 0) & (res > 0)))
g["fav_cover"] = np.where((line == 0) | (res == line), np.nan, ((line > 0) & (res > line)) | ((line < 0) & (res < line)))
g["over"] = np.where(g.total == g.total_line, np.nan, g.total > g.total_line)

base = g[g.grp == "Normal weeks (2-16)"]


def pval(vals, pool):
    """Share of random same-size samples of normal-week games at least as goofy as this group."""
    v = np.asarray(vals); p = np.asarray(pool)
    sims = rng.choice(p, size=(REPS, len(v))).mean(axis=1)
    return (sims >= v.mean()).mean()


def table(df, title):
    rows = []
    for name, x in list(df.groupby("grp")) + [("Thanksgiving Day games", df[df.tg_day])]:
        if not len(x): continue
        rows.append({"group": name, "games": len(x),
                     "spread miss": round(x.s_miss.mean(), 2), "p (spread)": round(pval(x.s_miss, base.s_miss), 3),
                     "total miss": round(x.t_miss.mean(), 2), "p (total)": round(pval(x.t_miss, base.t_miss), 3),
                     "miss by 14+": f"{x.wild.mean():.1%}", "dog won": f"{np.nanmean(x.dog_won):.1%}",
                     "fav covered": f"{np.nanmean(x.fav_cover):.1%}", "over": f"{np.nanmean(x.over):.1%}"})
    print(f"\n{title}")
    print(pd.DataFrame(rows).sort_values("group").to_string(index=False))


pd.set_option("display.width", 220)
print("Thanksgiving week by season:", TGW)
table(g, "VEGAS, 2015 to now: how far results landed from the closing lines")
print("p = chance that random normal-week games would miss by this much or more. Under 0.05 is worth taking seriously;"
      "\nwith about 15 games a week, one odd week is expected now and then.")

# this season, week by week, so you can see where last week ranks
now = g[g.season == g.season.max()]
wk = now.groupby("week").agg(games=("s_miss", "size"), spread_miss=("s_miss", "mean"), total_miss=("t_miss", "mean"),
                             dogs_won=("dog_won", "mean"), overs=("over", "mean")).round(2)
wk["rank (goofiest=1)"] = wk.spread_miss.rank(ascending=False).astype(int)
print(f"\n{int(g.season.max())} by week (Thanksgiving week is week {TGW.get(int(g.season.max()), '?')}):")
print(wk.to_string())

# Gridline's own walk-forward record in each group (2018 to 2025 backtest)
bp = os.path.join(W, "backtest_games_final.csv")
if not os.path.exists(bp):
    print("\nNo backtest_games_final.csv in", W, "- run run_all.sh first for the Gridline part."); sys.exit()
P = pd.read_csv(bp, low_memory=False, parse_dates=["gameday"])
P = tag(P)


def ats(pred, ln, act):
    pick = pred > ln; cv = act - ln; push = cv == 0
    w = np.where(pick, cv > 0, cv < 0)[~push]; return int(w.sum()), int((~w).sum())


rows = []
for name, x in list(P.groupby("grp")) + [("Thanksgiving Day games", P[P.tg_day])]:
    r = {"group": name, "games": len(x),
         "model spread miss": round((x.sm_final - x.result).abs().mean(), 2), "Vegas spread miss": round((x.spread_line - x.result).abs().mean(), 2),
         "model total miss": round((x.tm_final - x.total).abs().mean(), 2), "Vegas total miss": round((x.total_line - x.total).abs().mean(), 2)}
    for lab, col, ln, act, e in (("spread 1+", "sm_final", "spread_line", "result", 1), ("total 1.5+", "tm_final", "total_line", "total", 1.5)):
        s_ = x[(x[col] - x[ln]).abs() >= e]; a = ats(s_[col].values, s_[ln].values, s_[act].values)
        r[lab] = f"{a[0]}-{a[1]} ({a[0]/max(sum(a),1):.0%})"
    rows.append(r)
print("\nGRIDLINE walk-forward backtest, 2018 to 2025 (Vegas + adj models, the ones the bet log uses):")
print(pd.DataFrame(rows).sort_values("group").to_string(index=False))
print("Breakeven is 52.4%. A holiday group with ~50 graded bets needs to be far off (under ~40%) before it means much.")
