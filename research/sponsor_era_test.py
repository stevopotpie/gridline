"""Did NFL games change once sportsbooks became league partners (2021+)? Eras: 2015-17 no legal betting, 2018-20 legal but no
book partners, 2021-25 partners. OLS with robust SEs, controlling for short rest, rest gap, byes, odd game days, neutral sites,
late-season teams with settled records, teams out of contention, division games, spread size and total.
Usage: python3 -I sponsor_era_test.py <data dir with games.csv and pbp_<year>.parquet>. Nov 26 2026: no era effect on any outcome."""
import sys, os, pandas as pd, numpy as np, glob, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
D=sys.argv[1]
G=pd.read_csv(os.path.join(D,'games.csv'),low_memory=False)
g=G[(G.game_type=='REG')&G.result.notna()&G.season.between(2015,2025)&G.spread_line.notna()].copy()
# pregame records
rows=[]
for side,s in (('home',1),('away',-1)):
    rows.append(pd.DataFrame({'game_id':g.game_id,'season':g.season,'week':g.week,'team':g[f'{side}_team'],'w':(s*g.result>0)+0.5*(g.result==0)}))
t=pd.concat(rows).sort_values(['season','week']); t['gp']=t.groupby(['season','team']).cumcount(); t['wins']=t.groupby(['season','team']).w.cumsum()-t.w
t['pct']=np.where(t.gp>0,t.wins/t.gp.clip(lower=1),.5)
lastwk=g.groupby('season').week.max(); t['late']=t.week>=t.season.map(lastwk)-1
t['settled']=t.late&((t.pct>=.75)|(t.pct<=.30))
t['out']=(t.week>=10)&(t.pct<=.30)
S=t.pivot_table(index='game_id',columns=t.groupby('game_id').cumcount(),values=['settled','out'],aggfunc='first')
g=g.merge(t.groupby('game_id').agg(n_settled=('settled','sum'),n_out=('out','sum')),left_on='game_id',right_index=True)
# late-game stuff from pbp
R=[]
for f in sorted(glob.glob(os.path.join(D,'pbp_20*.parquet'))):
    p=pd.read_parquet(f,columns=['game_id','season_type','qtr','game_seconds_remaining','total_home_score','total_away_score','penalty','penalty_type'])
    p=p[p.season_type=='REG']; p['diff']=p.total_home_score-p.total_away_score
    pre=p[(p.qtr<=4)&(p.game_seconds_remaining>120)].groupby('game_id')[['total_home_score','total_away_score']].max()
    late=p[(p.qtr>=4)&((p.game_seconds_remaining<=300)|(p.qtr==5))&(p['diff'].abs()<=8)].groupby('game_id').penalty.sum().rename('late_flags')
    R.append(pre.join(late).join(p.groupby('game_id').penalty.sum().rename('flags')))
g=g.merge(pd.concat(R),left_on='game_id',right_index=True,how='left'); g['late_flags']=g.late_flags.fillna(0)
g['era']=np.select([g.season<=2017,g.season<=2020],['a_pre','b_legal'],'c_partner')
g['miss']=(g.result-g.spread_line).abs()
cf=np.sign(g.result-g.spread_line); c2=np.sign(g.total_home_score-g.total_away_score-g.spread_line)
g['flip']=((cf!=c2)&(cf!=0)).astype(float)
fav=np.sign(g.spread_line); g['fav_cover']=np.where(cf==0,np.nan,(cf==fav).astype(float))
g['upset']=((np.sign(g.result)==-fav)&(fav!=0)).astype(float)
g['over']=np.where(g.total==g.total_line,np.nan,(g.total>g.total_line).astype(float))
g['short']=((g.home_rest<=5)|(g.away_rest<=5)).astype(int)
g['restdiff']=(g.home_rest-g.away_rest).clip(-7,7)
g['bye']=((g.home_rest>=10)|(g.away_rest>=10)).astype(int)
g['oddday']=g.weekday.isin(['Saturday','Friday','Wednesday','Tuesday']).astype(int)
g['neutral']=(g.location=='Neutral').astype(int)
g['absline']=g.spread_line.abs()
g['messy']=((g.short==1)|(g.oddday==1)|(g.neutral==1)|(g.n_settled>0)|(g.n_out>0)).astype(int)
print('messy share by era:',g.groupby('era').messy.mean().round(3).to_dict(), 'week18 games', (g.week==18).sum())
ctrl='short + restdiff + bye + oddday + neutral + n_settled + n_out + div_game + absline + total_line'
out={}
for y in ['miss','flip','late_flags','fav_cover','upset','over']:
    d=g.dropna(subset=[y])
    r=smf.ols(f'{y} ~ C(era) + {ctrl}',d).fit(cov_type='HC1')
    ri=smf.ols(f'{y} ~ C(era)*messy + absline + total_line + div_game',d).fit(cov_type='HC1')
    out[y]=dict(mean_pre=d[d.era=='a_pre'][y].mean(),legal=r.params['C(era)[T.b_legal]'],legal_p=r.pvalues['C(era)[T.b_legal]'],
        partner=r.params['C(era)[T.c_partner]'],partner_lo=r.conf_int().loc['C(era)[T.c_partner]',0],partner_hi=r.conf_int().loc['C(era)[T.c_partner]',1],partner_p=r.pvalues['C(era)[T.c_partner]'],
        partnerXmessy=ri.params['C(era)[T.c_partner]:messy'],pXm_p=ri.pvalues['C(era)[T.c_partner]:messy'],
        short=r.params['short'],short_p=r.pvalues['short'],settled=r.params['n_settled'],settled_p=r.pvalues['n_settled'],oddday=r.params['oddday'],odd_p=r.pvalues['oddday'],out_=r.params['n_out'],out_p=r.pvalues['n_out'])
pd.set_option('display.width',250); print(pd.DataFrame(out).round(3).to_string())
# messy games raw by era
print(g.groupby(['messy','era']).agg(n=('miss','size'),miss=('miss','mean'),flip=('flip','mean'),late_flags=('late_flags','mean'),fav=('fav_cover','mean')).round(3).to_string())
print()
for c in ['short','oddday','neutral','n_settled','n_out']:
    x=g[g[c]>0]; print(c, x.groupby('era').agg(n=('over','size'),over=('over','mean')).round(3).T.to_dict())
x=g[g.messy==1]; print('messy over by season', x.groupby('season').over.mean().round(2).to_dict())
