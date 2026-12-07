"""Gridline weather pull: weather.gov hourly forecast for every outdoor NFL game in the next 4 days.
Runs on GitHub Actions (api.weather.gov is blocked from Claude's cloud workspace). Writes:
  weather/latest.json          per game: every hour in the window, plus the rule-based effect
  weather/latest_forecasts.csv game_id,temp_f,wind_mph,roof_closed,as_of,precip  (the file run_all.sh expects)
  weather/snapshots/weather_<UTC stamp>.json
Rules (gridline/WEATHER.md, Steven Dec 6 2026):
- window = kickoff - 1h to kickoff + 4h, every hour read
- rain share per hour: 70%+ = 1.0; 50 to 69% = 0.5 + 0.5*(p-50)/20; under 50% = 0; drizzle-only hours = 0
- full rain effect when rain covers most of the window; first or second half only = half
- wind counts when sustained 15+ mph (never gusts)
- precip column = 1 only when the game earns 70%+ of the full rain effect; the json keeps the exact share
Usage: python fetch_weather.py OUT_DIR
"""
import sys, os, json, csv, io, time, datetime as dt, urllib.request
from zoneinfo import ZoneInfo

OUT = sys.argv[1] if len(sys.argv) > 1 else "weather"
os.makedirs(os.path.join(OUT, "snapshots"), exist_ok=True)
UA = {"User-Agent": "gridline weather pull (github.com/stevopotpie/gridline)", "Accept": "application/geo+json"}
ET = ZoneInfo("America/New_York")
STAD = {"ARI": (33.528, -112.263), "ATL": (33.755, -84.401), "BAL": (39.278, -76.623), "BUF": (42.774, -78.787),
        "CAR": (35.226, -80.853), "CHI": (41.862, -87.617), "CIN": (39.095, -84.516), "CLE": (41.506, -81.700),
        "DAL": (32.748, -97.093), "DEN": (39.744, -105.020), "DET": (42.340, -83.046), "GB": (44.501, -88.062),
        "HOU": (29.685, -95.411), "IND": (39.760, -86.164), "JAX": (30.324, -81.637), "KC": (39.049, -94.484),
        "LA": (33.953, -118.339), "LAC": (33.953, -118.339), "LV": (36.091, -115.184), "MIA": (25.958, -80.239),
        "MIN": (44.974, -93.258), "NE": (42.091, -71.264), "NO": (29.951, -90.081), "NYG": (40.813, -74.074),
        "NYJ": (40.813, -74.074), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016), "SEA": (47.595, -122.332),
        "SF": (37.403, -121.970), "TB": (27.976, -82.503), "TEN": (36.166, -86.771), "WAS": (38.908, -76.864)}


def get(url, tries=3):
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))
        except Exception as e:
            print("  retry", url, e); time.sleep(3 + 3 * i)
    raise RuntimeError(url)


def share(p, text):
    t = (text or "").lower()
    if "rain" not in t and "shower" not in t and "snow" not in t: return 0.0
    if "drizzle" in t and "rain" not in t.replace("drizzle", ""): return 0.0
    if p >= 70: return 1.0
    if p >= 50: return 0.5 + 0.5 * (p - 50) / 20
    return 0.0


games = list(csv.DictReader(io.StringIO(urllib.request.urlopen(
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv", timeout=60).read().decode())))
now = dt.datetime.now(ET)
out, rows = [], []
for g in games:
    if g["result"] or g["roof"] == "dome" or g["home_team"] not in STAD or g["location"] == "Neutral": continue
    try:
        kick = dt.datetime.strptime(g["gameday"] + " " + (g["gametime"] or "13:00"), "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    except ValueError:
        continue
    if not (now - dt.timedelta(hours=4) <= kick <= now + dt.timedelta(days=4)): continue
    lat, lon = STAD[g["home_team"]]
    pt = get(f"https://api.weather.gov/points/{lat},{lon}")
    per = get(pt["properties"]["forecastHourly"])["properties"]["periods"]
    lo, hi = kick - dt.timedelta(hours=1), kick + dt.timedelta(hours=4)
    hours = []
    for p in per:
        s = dt.datetime.fromisoformat(p["startTime"]).astimezone(ET)
        if lo <= s < hi:
            pop = (p.get("probabilityOfPrecipitation") or {}).get("value") or 0
            wind = int(str(p.get("windSpeed", "0")).split()[0].split("to")[0] or 0) if p.get("windSpeed") else 0
            hours.append(dict(hour=s.strftime("%a %I %p"), pop=pop, text=p.get("shortForecast"), temp_f=p.get("temperature"),
                              wind_mph=wind, wind_dir=p.get("windDirection"), rain_share=round(share(pop, p.get("shortForecast")), 2)))
    if not hours: continue
    half = max(1, len(hours) // 2)
    first = sum(h["rain_share"] for h in hours[:half]) / half
    second = sum(h["rain_share"] for h in hours[half:]) / max(1, len(hours) - half)
    rain_effect = round((first + second) / 2, 2)            # 1.0 = full effect (about -2.5 pts); one half only = about 0.5
    wind_avg = round(sum(h["wind_mph"] for h in hours) / len(hours), 1)
    in_game = hours[1:] or hours
    wind_flag = sum(h["wind_mph"] >= 15 for h in in_game) >= len(in_game) / 2
    k = next((h for h in hours if h["hour"] == kick.strftime("%a %I %p")), hours[0])
    out.append(dict(game_id=g["game_id"], kickoff=kick.isoformat(), roof=g["roof"], first_half_rain=round(first, 2),
                    second_half_rain=round(second, 2), rain_effect=rain_effect, rain_pts=round(-2.5 * rain_effect, 1),
                    wind_avg_mph=wind_avg, wind_15_plus=wind_flag, hours=hours, source="api.weather.gov forecastHourly"))
    rows.append(dict(game_id=g["game_id"], temp_f=k["temp_f"], wind_mph=k["wind_mph"],
                     roof_closed=0, as_of=now.strftime("%a %I %p"), precip=int(rain_effect >= 0.7)))
    print(f"{g['game_id']}: rain {rain_effect:.2f} (1H {first:.2f}, 2H {second:.2f}), wind avg {wind_avg} mph, 15+ {wind_flag}")

stamp = dt.datetime.utcnow().strftime("%Y-%m-%d_%H%MZ")
doc = dict(pulled_at=now.isoformat(), games=out)
for f in ("latest.json", f"snapshots/weather_{stamp}.json"):
    json.dump(doc, open(os.path.join(OUT, f), "w"), indent=1)
with open(os.path.join(OUT, "latest_forecasts.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["game_id", "temp_f", "wind_mph", "roof_closed", "as_of", "precip"]); w.writeheader(); w.writerows(rows)
print(f"weather: {len(out)} outdoor games written")
