# Does recent form beat the spread? (Nov 22 2026)

Question (Steven, after betting CIN -6.5 on its last 4 wins by 22, 7, 17, 20): does a team's last 3 or last 5 games tell you something the line doesn't?

Data: nflverse games.csv, regular season 2010 to 2026 Week 11, closing spreads. Each team game is scored on its cover of the next game, using only games earlier in the same season. Script: form.py (rolling last 3 and last 5 average margin and ATS margin, bucketed).

## Results

| Last 3 avg margin | Team games | Next game cover | Avg line (team favored by) |
|---|---|---|---|
| Lost by 10+ | 1033 | 50.9% | -4.5 |
| Lost by 5 to 10 | 1085 | 51.1% | -2.3 |
| Lost by 0 to 5 | 1361 | 48.9% | -0.5 |
| Won by 0 to 5 | 1365 | 48.4% | +1.1 |
| Won by 5 to 10 | 1068 | 49.0% | +2.6 |
| Won by 10+ | 944 | 53.0% | +3.9 |

- Correlation with the next game's ATS margin: last 3 ATS 0.00, last 5 ATS 0.01, last 3 margin 0.02, last 5 margin 0.03. Effectively zero.
- Every bucket covers 48 to 53%, inside noise. The line column shows why: the market moves about 8 points from the coldest to the hottest teams, so form is already priced.
- CIN's spot (favored 6+, last 3 won by 15+ avg): 184 games, 45.7% cover. Leans slightly the other way but within noise (about 3.7 points of standard error). Favored 6+ with last 3 by 10+: 387 games, 50.4%.
- Hot ATS teams (last 3 covers by 7+ avg) by season: 2024 55.6% (81), 2025 50.7% (71), 2026 56.7% (30). Small samples, no consistent edge.

## Takeaway

Oddsmakers are all over recent form. Raw last 3 or last 5 results add nothing to the closing line, which matches the earlier runbook finding (early season ATS record vs rest of season, -0.03). Form helps only as part of a model that weighs it against everything else (Gridline's scoring form and market power ratings), not as a betting rule by itself. Fading hot big favorites is not a strong enough edge to bet blind either.
