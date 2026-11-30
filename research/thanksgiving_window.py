"""Thanksgiving window study: week before, Thanksgiving week and week after vs all other regular season weeks.
History 2015-2025 vs the current season. Usage: python3 -I thanksgiving_window.py <data dir>
data dir needs: games.csv (nflverse nfldata), pbp_<season>.parquet for 2015+, and the three thebigez8/NFLelo
nfl_results_*.csv files (used only to know which final scores had happened before 1999)."""
import sys, os, glob, numpy as np, pandas as pd
D = sys.argv[1]
a = pd.concat([pd.read_csv(os.path.join(D, f), usecols=["date", "season", "visitor.score", "home.score"])
               for f in ["nfl_results_1920-1969.csv", "nfl_results_1970-2001.csv"]])
a = a[a.season < 1999].rename(columns={"visitor.score": "away_score", "home.score": "home_score"})
G = pd.read_csv(os.path.join(D, "games.csv"), low_memory=False)
done = G[G.result.notna()].rename(columns={"gameday": "date"})
allg = pd.concat([a, done[["date", "season", "away_score", "home_score", "game_id"]]]).sort_values("date").reset_index(drop=True)
allg["key"] = allg[["away_score", "home_score"]].max(axis=1).astype(int).astype(str) + "-" + allg[["away_score", "home_score"]].min(axis=1).astype(int).astype(str)
allg["n_before"] = allg.groupby("key").cumcount()
g = G[(G.game_type == "REG") & (G.season >= 2015)].copy()
g["gd"] = pd.to_datetime(g.gameday)
def tgweek(s):
    th = [d for d in pd.date_range(f"{s}-11-01", f"{s}-11-30") if d.weekday() == 3][3]
    w = g[(g.season == s) & (g.gd == th)].week
    return w.iloc[0] if len(w) else np.nan
g["rel"] = g.week - g.season.map({s: tgweek(s) for s in g.season.unique()})
g = g[g.result.notna()].merge(allg[["game_id", "n_before"]], on="game_id", how="left")
g["bucket"] = np.select([g.rel == -1, g.rel == 0, g.rel == 1], ["week before", "Thanksgiving week", "week after"], "all other weeks")
g["miss"] = (g.result - g.spread_line).abs()
fav = np.sign(g.spread_line)
g["upset"] = (np.sign(g.result) == -fav) & (fav != 0)
g["over"] = np.where(g.total == g.total_line, np.nan, g.total > g.total_line)
g["pts_vs_total"] = g.total - g.total_line
g["rare"] = g.n_before <= 4
PF = ["Unsportsmanlike Conduct", "Face Mask (15 Yards)", "Face Mask", "Roughing the Passer", "Unnecessary Roughness", "Taunting", "Horse Collar Tackle"]
P = []
for f in sorted(glob.glob(os.path.join(D, "pbp_20*.parquet"))):
    p = pd.read_parquet(f, columns=["game_id", "season_type", "penalty", "penalty_type"])
    p = p[p.season_type == "REG"]
    P.append(pd.DataFrame({"game_id": p.game_id, "flags": p.penalty.fillna(0), "pers_fouls": p.penalty_type.isin(PF).astype(int)}).groupby("game_id").sum())
g = g.merge(pd.concat(P), left_on="game_id", right_index=True, how="left")
cur = int(g.season.max())
def tab(x):
    return x.groupby("bucket").agg(games=("miss", "size"), spread_miss=("miss", "mean"), upsets=("upset", "mean"), over=("over", "mean"),
        pts_vs_total=("pts_vs_total", "mean"), rare_score=("rare", "mean"), flags=("flags", "mean"), pers_fouls=("pers_fouls", "mean")
        ).reindex(["week before", "Thanksgiving week", "week after", "all other weeks"]).round(3)
pd.set_option("display.width", 250)
print("HISTORY 2015-%d" % (cur - 1)); print(tab(g[g.season < cur]).T.to_string())
print("\nSEASON %d" % cur); print(tab(g[g.season == cur]).T.to_string())
odd = g[(g.season == cur) & (g.bucket != "all other weeks") & ((g.n_before <= 4) | ((g.total - g.total_line).abs() >= 17) | ((g.result - g.spread_line).abs() >= 21))]
print("\n%d window outliers (rare score, 17+ off the total, or 21+ off the spread):" % cur)
print(odd[["week", "gameday", "away_team", "away_score", "home_team", "home_score", "spread_line", "total_line", "n_before"]].to_string(index=False))
