"""Rain restudy, OUTDOOR GAMES ONLY: measure the rain that actually fell during each game (hourly, at the stadium),
not just the kickoff weather note, and test what it does to totals, passing yards and the Gridline totals model.
Hourly rain comes from the free Open-Meteo archive (no key). First run downloads ~35 small files into data/rain/.
Usage: python3 -I rain_ingame_test.py GRIDLINE_DIR"""
import sys, os, glob, json, time, urllib.request, numpy as np, pandas as pd
from sklearn.linear_model import Ridge

W = sys.argv[1]; D = os.path.join(W, "data"); RD = os.path.join(D, "rain"); os.makedirs(RD, exist_ok=True)

# home stadium coordinates (team abbreviations as nflverse uses them, including old homes)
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
g = g[g.roof.isin(["outdoors", "open"]) & (g.location != "Neutral") & g.home_team.isin(STAD)].copy()   # outdoor only
print("outdoor games:", len(g))


def hourly(team):
    f = os.path.join(RD, f"{team}.csv")
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400:
        return pd.read_csv(f, parse_dates=["time"])
    lat, lon = STAD[team]
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=2015-08-01&end_date=%s"
           "&hourly=precipitation&timezone=America%%2FNew_York" % (lat, lon, (pd.Timestamp.now() - pd.Timedelta(days=2)).date()))
    for attempt in range(3):
        try:
            j = json.load(urllib.request.urlopen(url, timeout=60)); break
        except Exception as e:
            print("  retry", team, e); time.sleep(5)
    else:
        raise SystemExit(f"could not download rain for {team}")
    h = pd.DataFrame({"time": pd.to_datetime(j["hourly"]["time"]), "mm": j["hourly"]["precipitation"]}).dropna()
    # the archive runs a few days behind, so fill the last ~10 days (e.g. last night's game) from the recent-weather feed
    try:
        r = json.load(urllib.request.urlopen(("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s&past_days=10"
                      "&forecast_days=1&hourly=precipitation&timezone=America%%2FNew_York" % (lat, lon)), timeout=60))
        recent = pd.DataFrame({"time": pd.to_datetime(r["hourly"]["time"]), "mm": r["hourly"]["precipitation"]}).dropna()
        h = pd.concat([h, recent[recent.time > h.time.max()]])
    except Exception as e:
        print("  no recent rain for", team, e)
    h.to_csv(f, index=False); time.sleep(1); return h


# nflverse gametime is Eastern, so hours line up with the ET timestamps requested above
g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00")).dt.floor("h")
parts = []
for team, x in g.groupby("home_team"):
    h = hourly(team).set_index("time").mm
    x = x.copy()
    hr = lambda k: x.kick.map(lambda t: h.get(t + pd.Timedelta(hours=k), np.nan))
    for k in range(4): x[f"h{k}"] = hr(k)
    parts.append(x)
g = pd.concat(parts)
g["rain_kick"] = g.h0                                   # the hour of kickoff (roughly what the weather note sees)
g["rain_1h"] = g.h0 + g.h1                              # first half (about 2 hours)
g["rain_game"] = g[["h0", "h1", "h2", "h3"]].sum(axis=1, min_count=4)
g = g[g.rain_game.notna()]
g["late_rain"] = (g.rain_kick < 0.2) & (g[["h1", "h2", "h3"]].sum(axis=1) >= 1.0)   # dry at kickoff, rained later

# the current model's flag: rain or snow in the kickoff weather note
w = pd.concat([pd.read_parquet(f, columns=["game_id", "weather"]).drop_duplicates("game_id") for f in sorted(glob.glob(os.path.join(D, "pbp_20*.parquet")))])
s = w.weather.fillna("").str.lower()
w["note_wet"] = (s.str.contains("rain|shower|drizzle|storm|snow|flurr|sleet") & ~s.str.contains("chance|forecast|no rain")).astype(int)
g = g.merge(w[["game_id", "note_wet"]], on="game_id", how="left").fillna({"note_wet": 0})

# passing yards per game, both teams, vs those teams' season averages (so good offenses don't skew it)
p = pd.concat([pd.read_parquet(f, columns=["game_id", "season", "posteam", "passing_yards"]) for f in sorted(glob.glob(os.path.join(D, "pbp_20*.parquet")))])
ty = p.groupby(["game_id", "season", "posteam"]).passing_yards.sum().reset_index()
ty["vs_avg"] = ty.passing_yards - ty.groupby(["season", "posteam"]).passing_yards.transform("mean")
g = g.merge(ty.groupby("game_id").vs_avg.sum().rename("pass_vs_avg"), on="game_id", how="left")

g["diff"] = g.total - g.total_line
g["bucket"] = pd.cut(g.rain_1h, [-1, 0.2, 2, 6, 1e9], labels=["dry", "light (0.2-2 mm)", "moderate (2-6 mm)", "heavy (6+ mm)"])
pd.set_option("display.width", 200)
print("\nFIRST-HALF RAIN at the stadium, outdoor games:")
print(g[g["diff"] != 0].groupby("bucket", observed=True).agg(games=("diff", "size"), total_vs_line=("diff", "mean"),
      under=("diff", lambda d: (d < 0).mean()), pass_yds_vs_avg=("pass_vs_avg", "mean"),
      note_said_wet=("note_wet", "mean")).round(3).to_string())
lr = g[g.late_rain & (g["diff"] != 0)]
print(f"\nDry at kickoff, 1+ mm later: {len(lr)} games | total vs line {lr['diff'].mean():+.1f} | under {(lr['diff'] < 0).mean():.1%}"
      f" | the weather note called {lr.note_wet.mean():.0%} of them wet")
miss = g[(g.rain_1h >= 2) & (g.note_wet == 0)]
print(f"Moderate+ first-half rain the current flag missed: {len(miss)} of {(g.rain_1h >= 2).sum()} games")

# does it help the totals model? measured rain is an upper bound (a perfect forecast); forecasts will do less
src = open(os.path.join(W, "final_model.py")).read()
exec(src.split("g = pd.read_csv(sys.argv[1]")[0])
rain = g[["game_id", "rain_1h", "rain_game", "late_rain"]]
g = pd.read_csv(os.path.join(W, "games_features_plus.csv"), parse_dates=["gameday"], low_memory=False)
exec(src.split('OUT = sys.argv[2]\n')[1].split("done = g[")[0])
g = g.merge(rain, on="game_id", how="inner")            # inner join keeps outdoor games only
g["r1"] = np.log1p(g.rain_1h); g["rg"] = np.log1p(g.rain_game); g["r1_wind"] = g.r1 * np.clip(g.wind_mph - 10, 0, None)
done = g[g.result.notna() & g.spread_line.notna() & g.total_line.notna() & g.st_data & g.cand_data & g.mkt_diff.notna()].copy()


def ats(pred, line, act):
    pick = pred > line; cv = act - line; push = cv == 0
    ww = np.where(pick, cv > 0, cv < 0)[~push]; return int(ww.sum()), int((~ww).sum())


print("\nTotals model, outdoor games, walk-forward 2018 to 2025:")
for name, tx in [("current (kickoff note)", FINAL_T), ("+ 1st-half rain", FINAL_T + ["r1"]),
                 ("+ game rain", FINAL_T + ["rg"]), ("+ 1st-half rain x wind", FINAL_T + ["r1", "r1_wind"])]:
    out = []
    for season in range(2018, 2026):
        tr, te = done[done.season < season], done[done.season == season].copy()
        trr = tr.assign(rt=tr.total - tr.total_line)
        te["tm"] = te.total_line + Ridge(50).fit(trr[tx + ["total_line"]], trr.rt).predict(te[tx + ["total_line"]]); out.append(te)
    P = pd.concat(out); res = {}
    for e in (1, 1.5, 2):
        s_ = P[(P.tm - P.total_line).abs() >= e]; a = ats(s_.tm.values, s_.total_line.values, s_.total.values)
        res[e] = f"{a[0]}-{a[1]} ({a[0]/max(sum(a),1):.1%})"
    wp = P[P.rain_1h >= 2]; a = ats(wp.tm.values, wp.total_line.values, wp.total.values)
    print(f"  {name:24s} MAE {(P.tm - P.total).abs().mean():.3f} | 1+ {res[1]} | 1.5+ {res[1.5]} | 2+ {res[2]} | rainy 1st half {a[0]}-{a[1]}")
dm = done.assign(rt=done.total - done.total_line); tx = FINAL_T + ["r1"]
c = dict(zip(tx, Ridge(50).fit(dm[tx + ["total_line"]], dm.rt).coef_))["r1"]
for mm in (2, 6, 12): print(f"  points off the Vegas total for {mm} mm of first-half rain: {c * np.log1p(mm):+.1f}")

# spot check: the CIN at WAS Monday night game
cw = rain.merge(g[["game_id", "season", "week", "away_team", "home_team", "total", "total_line"]], on="game_id")
print("\nSpot check, Bengals at Commanders:")
print(cw[(cw.away_team == "CIN") & (cw.home_team == "WAS")].tail(2).round(1).to_string(index=False))
