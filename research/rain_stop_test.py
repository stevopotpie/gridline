"""Rain that stops: outdoor games where it rained in the first half and dried out in the second, vs games that stayed wet
or stayed dry. Does the under still hold, and does second-half scoring bounce back once the rain stops?
Hourly rain at the stadium comes from the free Open-Meteo archive (same source and cache as rain_ingame_test.py,
data/rain/<TEAM>.csv), so it needs archive-api.open-meteo.com reachable, or a data/rain folder from an earlier run.
Usage: python3 -I rain_stop_test.py GRIDLINE_DIR   (needs data/games.csv and data/pbp_20*.parquet)"""
import sys, os, glob, json, time, urllib.request, numpy as np, pandas as pd

W = sys.argv[1]; D = os.path.join(W, "data"); RD = os.path.join(D, "rain"); os.makedirs(RD, exist_ok=True)
STAD = {"ARI": (33.528, -112.263), "ATL": (33.755, -84.401), "BAL": (39.278, -76.623), "BUF": (42.774, -78.787),
        "CAR": (35.226, -80.853), "CHI": (41.862, -87.617), "CIN": (39.095, -84.516), "CLE": (41.506, -81.700),
        "DAL": (32.748, -97.093), "DEN": (39.744, -105.020), "DET": (42.340, -83.046), "GB": (44.501, -88.062),
        "HOU": (29.685, -95.411), "IND": (39.760, -86.164), "JAX": (30.324, -81.637), "KC": (39.049, -94.484),
        "LA": (33.953, -118.339), "LAC": (33.953, -118.339), "LV": (36.091, -115.184), "MIA": (25.958, -80.239),
        "MIN": (44.974, -93.258), "NE": (42.091, -71.264), "NO": (29.951, -90.081), "NYG": (40.813, -74.074),
        "NYJ": (40.813, -74.074), "OAK": (37.751, -122.201), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016),
        "SD": (32.783, -117.120), "SEA": (47.595, -122.332), "SF": (37.403, -121.970), "STL": (38.633, -90.188),
        "TB": (27.976, -82.503), "TEN": (36.166, -86.771), "WAS": (38.908, -76.864)}

g = pd.read_csv(os.path.join(D, "games.csv"), low_memory=False)
g = g[(g.game_type == "REG") & (g.season >= 2015) & g.result.notna() & g.total_line.notna()].copy()
g = g[g.roof.isin(["outdoors", "open"]) & (g.location != "Neutral") & g.home_team.isin(STAD)].copy()


def hourly(team):
    f = os.path.join(RD, f"{team}.csv")
    if os.path.exists(f):
        return pd.read_csv(f, parse_dates=["time"])
    lat, lon = STAD[team]
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=2015-08-01&end_date=%s"
           "&hourly=precipitation&timezone=America%%2FNew_York" % (lat, lon, (pd.Timestamp.now() - pd.Timedelta(days=2)).date()))
    for _ in range(3):
        try:
            j = json.load(urllib.request.urlopen(url, timeout=60)); break
        except Exception as e:
            print("  retry", team, e); time.sleep(5)
    else:
        raise SystemExit(f"could not download hourly rain for {team} (is archive-api.open-meteo.com reachable?)")
    h = pd.DataFrame({"time": pd.to_datetime(j["hourly"]["time"]), "mm": j["hourly"]["precipitation"]}).dropna()
    h.to_csv(f, index=False); time.sleep(1); return h


g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.floor("h")
parts = []
for team, x in g.groupby("home_team"):
    h = hourly(team).set_index("time").mm; x = x.copy()
    for k in range(4):
        x[f"h{k}"] = x.kick.map(lambda t: h.get(t + pd.Timedelta(hours=k), np.nan))
    parts.append(x)
g = pd.concat(parts).dropna(subset=["h0", "h1", "h2", "h3"])
g["r1"] = g.h0 + g.h1; g["r2"] = g.h2 + g.h3      # about the first and second half (3h+ games)

# halftime and final scores from play by play
p = pd.concat([pd.read_parquet(f, columns=["game_id", "qtr", "total_home_score", "total_away_score"]) for f in sorted(glob.glob(os.path.join(D, "pbp_20*.parquet")))])
ht = p[p.qtr <= 2].groupby("game_id")[["total_home_score", "total_away_score"]].max().sum(axis=1).rename("pts_1h")
g = g.merge(ht, left_on="game_id", right_index=True, how="left")
g["pts_2h"] = g.total - g.pts_1h
g["diff"] = g.total - g.total_line
# expected 2nd half points = the share of the total line dry games score after halftime
dry = (g.r1 < 0.2) & (g.r2 < 0.2)
share2 = (g[dry].pts_2h / g[dry].total_line).mean()
g["exp_2h"] = g.total_line * share2; g["exp_1h"] = g.total_line * (1 - share2)

g["pattern"] = np.select([(g.r1 >= 1) & (g.r2 < 0.2), (g.r1 >= 1) & (g.r2 >= 1), (g.r1 < 0.2) & (g.r2 >= 1), dry],
                         ["rain then stopped", "rain all game", "dry then rain", "dry all game"], "mixed / light")
heavy = (g.r1 >= 4)
g.loc[(g.pattern == "rain then stopped") & heavy, "pattern"] = "heavy rain then stopped"
pd.set_option("display.width", 220)
t = g[g["diff"] != 0].groupby("pattern").agg(games=("diff", "size"), under=("diff", lambda d: (d < 0).mean()),
    total_vs_line=("diff", "mean"), first_half_vs_exp=("pts_1h", lambda s: (s - g.loc[s.index, "exp_1h"]).mean()),
    second_half_vs_exp=("pts_2h", lambda s: (s - g.loc[s.index, "exp_2h"]).mean()))
print(f"outdoor games with hourly rain: {len(g)} | dry games score {share2:.1%} of the total line after halftime")
print(t.round(3).to_string())
x = g[g.pattern.str.contains("then stopped")]
print("\nrain-then-stopped games by halftime position (total so far vs the line's expected 1st half):")
x = x.assign(ahead=np.where(x.pts_1h <= x.exp_1h - 3, "1H under by 3+", np.where(x.pts_1h >= x.exp_1h + 3, "1H over by 3+", "1H near pace")))
print(x[x["diff"] != 0].groupby("ahead").agg(games=("diff", "size"), under=("diff", lambda d: (d < 0).mean()),
      second_half_vs_exp=("pts_2h", lambda s: (s - x.loc[s.index, "exp_2h"]).mean())).round(3).to_string())
