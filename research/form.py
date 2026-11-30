import sys, pandas as pd, numpy as np
g = pd.read_csv(sys.argv[1])
g = g[(g.game_type=="REG") & g.result.notna() & g.spread_line.notna() & (g.season>=2010)]
rows=[]
for _,r in g.iterrows():
    # result = home - away; spread_line positive = home favored
    rows.append(dict(season=r.season,week=r.week,date=r.gameday,team=r.home_team,opp=r.away_team,
        margin=r.result, line=r.spread_line, ats=r.result-r.spread_line))
    rows.append(dict(season=r.season,week=r.week,date=r.gameday,team=r.away_team,opp=r.home_team,
        margin=-r.result, line=-r.spread_line, ats=-r.result+r.spread_line))
t = pd.DataFrame(rows).sort_values(["team","date"])
gp = t.groupby(["team","season"])
for k in (3,5):
    t[f"ats{k}"] = gp.ats.transform(lambda s: s.shift(1).rolling(k).mean())
    t[f"mar{k}"] = gp.margin.transform(lambda s: s.shift(1).rolling(k).mean())
t["cover"] = np.where(t.ats>0,1,np.where(t.ats<0,0,np.nan))
def tab(col, bins, labels):
    d = t.dropna(subset=[col,"cover"]).copy()
    d["b"] = pd.cut(d[col], bins, labels=labels)
    out = d.groupby("b",observed=True).agg(n=("cover","size"), cover=("cover","mean"), next_ats=("ats","mean"), line=("line","mean"))
    print(f"\n== {col} ==\n", out.round(3).to_string())
    print("corr with next ATS:", round(d[col].corr(d.ats),3))
B=[-99,-10,-5,0,5,10,99]; L=["<=-10","-10..-5","-5..0","0..5","5..10",">10"]
for c in ("ats3","ats5","mar3","mar5"): tab(c,B,L)
# CIN-like: last 3 margin >=15
d=t.dropna(subset=["mar3","cover"])
h=d[d.mar3>=15]; print("\nlast3 margin>=15: n",len(h),"cover",round(h.cover.mean(),3),"avg line",round(h.line.mean(),2))
h=d[(d.mar3>=15)&(d.line<=-6)]; print("…and favored 6+: n",len(h),"cover",round(h.cover.mean(),3))
for s in (2024,2025,2026):
    x=d[(d.season==s)&(d.ats3>=7)]; print(s,"ats3>=7 n",len(x),"cover",round(x.cover.mean(),3))
h=d[(d.mar3>=15)&(d.line>=6)]; print("FIX favored 6+ & last3>=15: n",len(h),"cover",round(h.cover.mean(),3),"next_ats",round(h.ats.mean(),2))
h=d[(d.mar3>=10)&(d.line>=6)]; print("favored 6+ & last3>=10: n",len(h),"cover",round(h.cover.mean(),3))
h=d[(d.mar3>=10)&(d.line>=6)&(d.line<=7.5)]; print("favored 6-7.5 & last3>=10: n",len(h),"cover",round(h.cover.mean(),3))
