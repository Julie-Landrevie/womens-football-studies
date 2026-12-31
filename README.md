# Women’s football studies

Ten short studies on women’s football. Each one asks a question, uses open data, gives an answer with its 95% confidence interval, states its limits, and is published even when the result is null.

| Study | Question | Short answer |
|---|---|---|
| [1](#study-1--which-statistics-are-reliable-over-a-season) | Which per-90 statistics can be trusted over a season? | 22 out of 24 in the WSL, but defensive actions need far more minutes |
| [2](#study-2--what-share-of-chances-comes-from-set-pieces) | What share of xG comes from set pieces? | 39.8%, the same as in men’s football; the definition matters more than gender |
| [3](#study-3--penalties-where-with-which-foot-and-how-often-are-they-scored) | Where do women take their penalties, and do they score as often as men? | Low, rarely in the centre; no measurable difference in conversion |
| [4](#study-4--are-the-most-intense-styles-more-common-in-the-wsl) | Are intense styles more common in the WSL than in the Premier League? | More pressures and recoveries, far fewer progressive carries and aerial duels |
| [5](#study-5--liga-f-does-passing-more-phase-by-phase-go-with-points) | In Liga F, does passing more go with more points? | Not within a team; between teams, unconfirmed |
| [6](#study-6--five-womens-leagues-same-link-everywhere-same-style) | Do five leagues share the same link, and the same style? | The link is weak; style belongs to teams more than to leagues |
| [7](#study-7--the-big-stadium-a-good-deal-for-womens-teams) | What does playing in the men’s stadium change? | Nearly five times the crowd; no visible change on the pitch, and no visible rise afterwards at the usual ground |
| [8](#study-8--corners-what-can-be-trusted-after-one-season) | On corners, which numbers can be trusted after one season? | How a team plays them that season, not what they bring; goals from corners do not carry over to the next season |
| [9](#study-9--defensive-actions-count-them-or-value-them) | Is it better to count defensive actions or to value them, and does either say who defends better? | Counting is reliable sooner (840 minutes against 4,600), but neither says who defends better: selected defenders make fewer actions |
| [10](#study-10--when-a-player-changes-club-which-statistics-follow-her) | When a player changes club, which statistics follow her? | Completed passes and carries mostly take the level of the new team; dribbles, tackles and duels do not depend on the team’s level |

Data: **StatsBomb Open Data** (https://github.com/statsbomb/open-data), under the terms of the StatsBomb licence; study 7: **English Wikipedia** (CC BY-SA 4.0); study 8, seasons: **American Soccer Analysis** (https://www.americansocceranalysis.com, CC BY-SA 4.0) and the **nwslR** package.

```bash
pip install pandas numpy pytest scikit-learn
python scripts/study2_set_pieces.py         # downloads the events (cached in data/) and computes
python scripts/study2_differences.py        # gaps between groups, 95% CI
python scripts/study3_penalties.py          # study 3 (reads the shots extracted by study 2)
python scripts/study3b_baseline_to_beat.py  # study 3: the baseline to beat when predicting a penalty
python scripts/study1_reliability.py        # study 1 (downloads the full events, ~5 min)
python scripts/study4_top_quarter.py        # study 4 (reads the player-match data from study 1)
python scripts/study5_phases_ligaf.py       # study 5 (downloads the 240 matches of Liga F 2023/24)
python scripts/study6_leagues.py            # study 6 (five leagues, ~2.3 GB the first time)
python scripts/study7_fetch.py              # study 7: Wikipedia pages of the Women’s Super League
python scripts/study7_big_stadium.py        # study 7: stands and pitch
python scripts/study7b_after.py             # study 7: crowds at the usual ground after the big stadium
python scripts/study8_corners.py            # study 8: direct corners (~3 GB of events the first time)
python scripts/study8b_short_corners.py     # study 8: short corners and all corners together
bash scripts/study8d_fetch_nwsl.sh           # study 8: NWSL chances from corners, 2016-2026
python scripts/study8d_seasons.py            # study 8: from one season to the next
python scripts/study8c_influences.py        # study 8: risk, team, league, score, style, men (~4.5 GB more)
python scripts/study9_defensive_value.py    # study 9: model, values, reliability (~2.5 GB, 10 to 20 min of computing)
python scripts/study9b_validity.py          # study 9: which measure is right? (after the previous one)
python scripts/study10_portability.py       # study 10: players in two clubs (~3.5 GB, 10 min of computing)
python -m pytest -q tests
```

---

## Study 1 — Which statistics are reliable over a season?

![Minutes needed before a statistic is reliable](figures/study1_reliability.png)

**Question.** Among the per-90 statistics used in recruitment, which ones really describe a player over a season, and which ones change at random from one half of the season to the other?

**Data.** FA WSL 2018/19, 2019/20, 2020/21 and 2023/24 (487 outfield player-seasons ≥ 900 min). Women’s control: Frauen-Bundesliga, Liga F and Serie A Women 2023/24, NWSL 2023 (619). Men’s comparison: Premier League 2015/16 (300), control Liga 2015/16 (320). Goalkeepers excluded.

**Method.**
- Player × match table: minutes played (starts, substitutions, red cards) and 24 statistics taken from the events.
- Split-half reliability: each player’s matches are randomly split into two halves. The per-90 statistic is computed on each half, then correlated between the two halves across all players. The Spearman-Brown formula brings the result back to a full season. 200 splits, median.
- Reading: ≥ 0.7 reliable; 0.5-0.7 use with caution; < 0.5 noise.
- **Comparison at equal minutes**: a WSL season has about 22 matches, against 38 in the Premier League (703 minutes per half-season against 1,080). To compare them, reliability is projected to 1,000 minutes, and the minutes needed to reach 0.7 are given (Spearman-Brown projection).
- Thresholds tested: 600, 900 and 1,500 minutes; detail by position group (defence, midfield, attack).

**Results.**
1. **Over a season, 22 statistics out of 24 are reliable in the WSL**, all positions together. Only interceptions (0.70, borderline) and blocks (0.62) call for caution.
2. **Defensive actions need far more minutes.** Passes, carries, pressures and shots become reliable within 160 to 330 minutes, or 2 to 4 matches. Tackles and ball recoveries need 900 to 1,000 minutes, fouls and interceptions 1,200 to 1,430, and blocks **2,026 minutes, more than a full season as a starter in the WSL**.
3. **At equal minutes, women’s statistics are as reliable as men’s**: average gap of −0.02 at 1,000 minutes. The gap seen over a season mostly comes from season length (22 matches against 38). One clear exception: aerial duels, less reproducible in the WSL (0.82 against 0.93 at 1,000 minutes).
4. **Position by position, fewer statistics are reliable.** At 1,000 minutes, 14 to 18 statistics out of 24 are reliable in the WSL depending on the position group. Defenders’ xG is noise (0.48).

| Statistic (WSL, all positions) | Reliability over a season | At 1,000 min, WSL | At 1,000 min, Premier League | Minutes for 0.7, WSL | Minutes for 0.7, Premier League |
|---|---|---|---|---|---|
| Passes completed | 0.95 | 0.93 | 0.92 | 163 | 197 |
| Long passes | 0.95 | 0.93 | 0.91 | 175 | 240 |
| Passes attempted | 0.95 | 0.93 | 0.92 | 178 | 200 |
| Clearances | 0.93 | 0.91 | 0.93 | 230 | 186 |
| Ball losses | 0.93 | 0.91 | 0.92 | 237 | 192 |
| Carries | 0.93 | 0.90 | 0.91 | 265 | 221 |
| Progressive passes | 0.92 | 0.89 | 0.90 | 281 | 265 |
| Pressures | 0.92 | 0.89 | 0.88 | 292 | 324 |
| Shots (non-penalty) | 0.91 | 0.88 | 0.86 | 327 | 380 |
| Crosses | 0.91 | 0.88 | 0.88 | 331 | 308 |
| Progressive carries | 0.90 | 0.87 | 0.90 | 353 | 257 |
| Dribbles attempted | 0.90 | 0.86 | 0.89 | 375 | 302 |
| Passes into the box | 0.89 | 0.85 | 0.86 | 415 | 367 |
| xG (non-penalty) | 0.88 | 0.84 | 0.79 | 434 | 614 |
| Aerial duels | 0.86 | 0.82 | 0.93 | 513 | 179 |
| Shot assists | 0.86 | 0.81 | 0.81 | 554 | 532 |
| Aerial duels won | 0.85 | 0.80 | 0.91 | 567 | 237 |
| Successful dribbles | 0.83 | 0.78 | 0.81 | 650 | 539 |
| Fouls won | 0.80 | 0.74 | 0.77 | 830 | 710 |
| Ball recoveries | 0.78 | 0.72 | 0.77 | 925 | 705 |
| Tackles | 0.77 | 0.70 | 0.77 | 983 | 697 |
| Fouls committed | 0.73 | 0.66 | 0.65 | 1,212 | 1,280 |
| Interceptions | 0.70 | 0.62 | 0.65 | 1,426 | 1,239 |
| Blocks | 0.62 | 0.54 | 0.48 | 2,026 | 2,536 |

Files: `results/study1_reliability.csv` (all groups, thresholds and position groups), `results/study1_player_matches.csv.gz` (player × match table).

**Limits.**
- “Reliable” means “reproducible from one half of the season to the other”. Part of this stability comes from the team and its playing style (a player in a dominant team makes more passes), not only from the player.
- With all positions together, differences between positions inflate reliability: this is why the detail by position group is given.
- Positions are grouped broadly (a full-back and a centre-back are both in defence).
- The projection to 1,000 minutes assumes that reliability follows the Spearman-Brown formula.
- Men’s comparison on a single season (2015/16).

---

## Study 2 — What share of chances comes from set pieces?

**Question.** What share of non-penalty xG comes from corners, free kicks and throw-ins in women’s competitions, and is it more or less than in men’s football?

**Data.** All the women’s competitions in StatsBomb Open Data: FA WSL 2018/19, 2019/20, 2020/21 and 2023/24; Frauen-Bundesliga, Liga F and Serie A Women 2023/24; NWSL 2018 and 2023; Euros 2022 and 2025; World Cups 2019 and 2023. In total, 1,310 matches and 33,924 shots. Men’s comparison: Premier League, Liga, Serie A and Ligue 1 2015/16, plus the Bundesliga 2015/16 (only 34 matches in the open data), or 1,551 matches and 38,318 shots.

**Definitions, set before looking at the results.**
- Excluded: penalties and shoot-outs.
- A shot comes from a set piece if its possession started with a corner, a free kick or a throw-in (`play_pattern`).
- **Definition used, “opponent’s half”**: the restart that opens the possession is taken in the opponent’s half (x ≥ 60 out of 120). This is what a staff calls an attacking set piece.
- Variants, to measure how sensitive the result is to the definition: broad definition (any restart, anywhere), no throw-ins, and strict window (the shot is one of the first 3 on-ball actions of the possession).
- 95% confidence intervals: bootstrap over matches (1,000 draws per competition, 2,000 for the gaps), because shots from the same match are not independent.

![Share of xG from set pieces](figures/study2_set_pieces.png)

**Results.**

| Definition | Women | Men | Gap, women − men (95% CI) |
|---|---|---|---|
| **Opponent’s half** | **39.8%** | **39.8%** | **0.0 points [−1.3, +1.3]** |
| Strict window (3 actions) | 17.3% | 17.8% | −0.6 [−1.5, +0.3] |
| No throw-ins | 31.1% | 34.5% | −3.4 [−4.7, −2.1] |
| Broad | 50.0% | 51.5% | −1.5 [−2.9, −0.1] |

1. **No difference between women and men** with the definition used: 39.8% on both sides, a gap of 0.0 points [−1.3, +1.3].
2. **The definition matters far more than gender**: from 17% to 50% depending on the definition, while the gap between women and men never exceeds 3.4 points. Any figure for the “share of set pieces” should therefore come with its definition.
3. **Women’s tournaments rely on set pieces more than leagues do**: +4.2 points [+1.6, +7.0] with the definition used (43.4% against 39.2%), and the same direction with the other definitions. World Cup 2023: 46.9% [42.1, 51.8].
4. **The breakdown differs slightly.** Women’s football has slightly more from corners (17.1% of xG against 15.7%) and throw-ins (13.6% against 11.9%), and less from free kicks (9.0% against 12.2%). Direct free kicks make up 12.5% of free-kick xG, against 16.7% for men.

![Share of set pieces by definition, women and men](figures/study2_definitions.png)

**By competition (opponent’s half).**

| Competition | Matches | Shots | Share of xG (95% CI) | Strict window | Broad | Share of goals |
|---|---|---|---|---|---|---|
| FA WSL 2018/19 | 107 | 2,792 | 43.5% [40.1, 46.9] | 19.0% | 53.7% | 38.0% |
| FA WSL 2019/20 | 87 | 2,201 | 39.6% [36.0, 43.2] | 15.6% | 50.4% | 36.7% |
| FA WSL 2020/21 | 131 | 3,212 | 38.3% [35.4, 41.5] | 16.4% | 48.0% | 40.1% |
| FA WSL 2023/24 | 132 | 3,506 | 37.9% [34.8, 40.9] | 16.2% | 48.1% | 37.6% |
| Frauen-Bundesliga 2023/24 | 132 | 3,266 | 40.0% [37.0, 43.2] | 19.3% | 51.5% | 42.1% |
| Liga F 2023/24 | 240 | 6,114 | 38.5% [36.2, 40.7] | 15.4% | 49.2% | 37.1% |
| Serie A Women 2023/24 | 130 | 3,687 | 39.5% [36.4, 42.4] | 19.1% | 49.7% | 36.9% |
| NWSL 2018 | 36 | 1,034 | 36.4% [31.7, 41.4] | 16.5% | 44.5% | 35.1% |
| NWSL 2023 | 137 | 3,490 | 39.3% [36.7, 42.0] | 15.5% | 49.0% | 36.1% |
| Euro 2022 | 31 | 871 | 42.0% [35.5, 48.3] | 21.6% | 51.5% | 47.0% |
| Euro 2025 | 31 | 862 | 37.2% [32.0, 41.9] | 15.2% | 48.8% | 33.7% |
| World Cup 2019 | 52 | 1,281 | 44.7% [40.6, 48.7] | 20.9% | 54.3% | 42.5% |
| World Cup 2023 | 64 | 1,608 | 46.9% [42.1, 51.8] | 20.3% | 54.7% | 40.4% |
| Premier League 2015/16 | 380 | 9,817 | 41.4% [39.4, 43.2] | 18.1% | 51.6% | 41.5% |
| Liga 2015/16 | 380 | 9,071 | 38.5% [36.7, 40.4] | 16.7% | 50.4% | 37.4% |
| Serie A 2015/16 | 380 | 9,877 | 39.8% [38.0, 41.6] | 16.9% | 51.8% | 40.6% |
| Ligue 1 2015/16 | 377 | 8,723 | 39.5% [37.3, 41.5] | 19.6% | 52.1% | 37.1% |
| Bundesliga 2015/16 | 34 | 830 | 39.9% [34.4, 45.4] | 18.6% | 51.4% | 36.6% |

Files: `results/study2_by_competition.csv`, `results/study2_differences.csv`, `results/study2_opponent_half_detail.csv`, raw shots in `results/study2_shots.csv.gz`.

**Limits.**
- `play_pattern` describes the start of the possession: a possession that starts with a corner can last a long time. The strict window bounds this bias, hence the gap between definitions.
- The men’s comparison covers 2015/16, the women’s competitions 2018-2025: football may have changed in between.
- Tournaments and leagues should be compared with care: few matches per tournament and very uneven opposition.
- The open data do not always cover every match of a season (Bundesliga 2015/16: 34 matches).
- Figures published elsewhere (for example about 23% over 12 leagues) rest on other definitions: they cannot be compared directly with these.

---

## Study 3 — Penalties: where, with which foot, and how often are they scored?

![Penalty map](figures/study3_penalties.png)

**Question.** Where do women take their penalties, with which foot, and does conversion change with the zone? Is it different for men?

**Data.** Same competitions as study 2: 362 women’s in-match penalties and 87 in shoot-outs (World Cups and Euros), 410 men’s in-match penalties (2015/16 leagues, no shoot-outs).

**Method.** End zone (`end_location`): three thirds of the goal in width, two halves in height, off target kept apart. On the map, zones are seen **by the goalkeeper**: her right is the shooter’s left. In the result files, sides are seen by the shooter. Natural side: the shooter’s left for a right-footed player, her right for a left-footed one. Conversion = goal. Wilson intervals for rates, Newcombe intervals for gaps. Power calculation: number of penalties needed to detect a 5-point gap (two-sided 5% test, 80% power).

**Results.**
1. **Same in-match conversion for women and men**: 76.2% [71.6, 80.3] against 75.1% [70.7, 79.1], a gap of +1.1 points [−5.0, +7.1]. **A null result, and an expected one**: detecting a 5-point gap would take about 1,070 penalties per group.
2. **Conversion drops in shoot-outs**: 60.9% [50.4, 70.5] over 87 penalties, or −15.3 points [−26.6, −4.7] compared with matches. More shots are also off target (6.9% against 1.9%).
3. **Women shoot low (79%) and rarely in the centre (6%, against 12% for men).** The most common zone is low, to the goalkeeper’s right (45%).
4. **No proven gap by zone or foot.** High shots are scored slightly more often by women (+10.4 points [−0.4, +18.8], 77 high shots), but without certainty. Going for the natural or the opposite side changes nothing measurable (+2.0 points [−6.9, +11.4]).
5. **The baseline to beat when predicting the direction.** Over the 355 on-target in-match women’s penalties, guessing at random gives 33%; guessing in proportion to the usual distribution, 46%; always answering “shooter’s left”, 55%. In shoot-outs (81 on target): 33%, 41% and 48%. A model that claims 17 right out of 20 (85%) has a Wilson interval of 64 to 95%: it should be compared with these rules, not with 33%.

Files: `results/study3_conversion.csv`, `study3_zones.csv`, `study3_side_by_foot.csv`, `study3_comparisons.csv`, `study3_baseline_to_beat.csv`.

**Limits.**
- Small sample: most comparisons cannot settle the question, and that is the result itself.
- For a saved shot, StatsBomb records where the goalkeeper touches the ball, not the zone aimed at.
- Shoot-outs only come from tournaments (World Cups, Euros), in-match penalties mostly from leagues: the pressure differs, but so do the takers.
- No information on the goalkeeper’s position or dive.
- Men’s comparison on 2015/16 only.

---

## Study 4 — Are the most intense styles more common in the WSL?

![Top-quarter test](figures/study4_top_quarter.png)

**Question.** The “SCOUTED Pro: Women’s Football Edition” report (SCOUTED × SkillCorner, December 2026) compares leagues with a simple test: what share of players reaches the level of the top 25% of Premier League players, position by position? Does this test, repeated with StatsBomb event statistics, give the same picture?

**Data.** Player-seasons from study 1 with at least 900 minutes: FA WSL (4 seasons), other women’s leagues (Frauen-Bundesliga, Liga F, Serie A Women 2023/24, NWSL). Reference: Premier League 2015/16. Men’s control group: Liga 2015/16, to see what the test gives between two men’s leagues.

**Method.** Most frequent position group of the season (defence, midfield, attack; goalkeepers excluded). For each per-90 statistic and position group, threshold = 75th percentile of Premier League players. If the style were just as common, 25% of women players would clear it.

**Results.**

| Per-90 statistic | WSL | Other women’s leagues | Liga 2015/16 (control) |
|---|---|---|---|
| Ball recoveries | 42% | 48% | 20% |
| Pressures | 39% | 48% | 28% |
| Progressive carries | 12% | 11% | 24% |
| Aerial duels | 4% | 4% | 23% |

1. **More pressures and ball recoveries** than the men’s threshold: 39% of WSL players clear the top quarter for pressures (65% of attackers), 42% for recoveries.
2. **Far fewer progressive carries and aerial duels**: 12% (4% of midfielders) and 4%.
3. **The men’s control group stays close to 25%** for these four statistics (20 to 28%): the gap seen in women’s leagues is not an artefact of the test.

Files: `results/study4_top_quarter.csv`, `study4_top_quarter_by_position.csv`.

**Limits.**
- Comparison with an old men’s season (2015/16), the only one available in full in the open data.
- A per-90 statistic also depends on possession time and match tempo: more pressures can mean more time spent without the ball, not a chosen style.
- Event data do not measure physical intensity: this test does not replace SkillCorner’s, which is based on tracking.

---

## Study 5 — Liga F: does passing more, phase by phase, go with points?

![Liga F, rank of each team by phase](figures/study5_phases_ligaf.png)

**Question.** Roberto López del Campo (LALIGA, Football Innovation Hub, December 2026) showed that in LALIGA 2025/26 the teams that pass most per minute of possession take more points. What about Liga F, and does it hold within the same team from one match to the next?

**Data.** Liga F 2023/24, 240 matches, 16 teams (StatsBomb Open Data).

**Method.**
- Phases by ball position: build-up (defensive third), progression (middle third), creation (final third), plus the counter-attack.
- Two definitions of the counter-attack, compared: **A**, possession tagged “From Counter” by StatsBomb; **B**, possession that starts in the team’s own half and reaches the final third within 15 seconds.
- Possession time: each action gets the time until the team’s next action, capped at 10 seconds.
- Link with points: between teams (season rate and points), within a team (gaps to its own average, match by match), and head-to-head (does the team that passes more win?).

**Results.**

| Phase | Share of time | Between teams (r) | Within a team (r) | The team that passes more wins |
|---|---|---|---|---|
| Overall | 100% | +0.56 | −0.14 | 51% (196 matches) |
| Build-up | 29% | +0.22 | −0.16 | 46% |
| Progression | 44% | +0.45 | −0.05 | 52% |
| Creation | 26% | +0.77 | −0.10 | 55% |
| Counter-attack A | 0.3% | −0.05 | −0.21 | 6 matches only |
| Counter-attack B | 14% | +0.57 | +0.02 | 53% |

1. **Within a team, no**: a team does not take more points on the days it passes more (−0.14, 95% CI −0.22 to −0.07). Passing more is not a match-by-match recipe.
2. **Between teams, a lead to confirm**: those that pass most took more points (+0.56, and +0.77 in the final third), but with 16 teams the 95% interval of the +0.56 runs from −0.05 to +0.85, and the link does not clearly show up in four other leagues (study 6). *(Reading corrected in December 2026: a first version said “between teams, yes”.)*
3. **The head-to-head is a coin toss**: the team that passes more wins 51% of the 196 decisive matches.
4. **The definition of the counter-attack changes everything**: 0.3% of possession time with A, 14% with B.

Files: `results/study5_results.csv`, `study5_ranks.csv`, `study5_team_matches.csv`.

**Limits.**
- A single season, 16 teams: the between-team correlation rests on 16 points (95% interval of +0.56: −0.05 to +0.85); see study 6, which repeats the calculation on five leagues.
- Possession time is rebuilt from the events, not measured.
- Correlation, not causation: a team in the lead may pass less to manage the game.

---

## Study 6 — Five women’s leagues: same link everywhere? Same style?

![Style matrix of five women’s leagues](figures/study6_league_styles.png)

**Questions.** (1) Does the Liga F result from study 5 hold in other leagues? (2) Does each women’s league have its own style?

**Data.** FA WSL, Frauen-Bundesliga, Liga F and Serie A Women 2023/24, NWSL 2023 (regular season): 766 matches, 62 teams (StatsBomb Open Data).

**Method.**
- Phases: same definitions as study 5 (counter-attack B). Points per match. Five leagues together: gaps to each league’s average. 95% intervals by bootstrap, over teams (between teams) or matches (within a team); Wilson for the head-to-head.
- Style: eight dimensions chosen before looking at the results, one value per team over the season, then the league average. Gap to the average of the five leagues, in standard deviations between teams of the same league. **A** at least +0.5; **B** between 0 and +0.5; **C** between −0.5 and 0; **D** −0.5 or less; **=** when the 95% interval (bootstrap over teams) contains 0. A letter says “more” or “less”, never “better”.
- Layout inspired by the physical matrix of SkillCorner and SCOUTED (December 2026), which is based on tracking data; here, events only.

**Result 1: passing more and taking points.**

| League | Between teams (r) | Within a team (r) | The team that passes more wins |
|---|---|---|---|
| FA WSL | −0.07 [−0.58, +0.58] | −0.02 [−0.13, +0.11] | 44% [35, 54], 108 matches |
| Frauen-Bundesliga | +0.31 [−0.26, +0.86] | −0.19 [−0.30, −0.08] | 45% [36, 55], 108 matches |
| Liga F | +0.56 [−0.05, +0.85] | −0.14 [−0.22, −0.07] | 51% [44, 58], 196 matches |
| Serie A Women | +0.14 [−0.46, +0.65] | +0.00 [−0.12, +0.11] | 54% [45, 63], 107 matches |
| NWSL 2023 | −0.10 [−0.58, +0.35] | −0.09 [−0.19, +0.01] | 45% [36, 55], 99 matches |
| Five leagues | +0.29 [+0.01, +0.51] | −0.10 [−0.14, −0.05] | 49% [45, 52], 618 matches |

1. **The between-team link seen in Liga F does not clearly show up elsewhere**: the intervals are wide (10 to 16 teams per league) and all contain 0, Liga F included. With the five leagues together, it is weak (+0.29 [+0.01, +0.51]), and clearer in the final third (+0.41 [+0.13, +0.60]).
2. **Within a team, the absence of gain is confirmed**: −0.10 [−0.14, −0.05]. Passing more than usual does not go with more points.
3. **The head-to-head is still a coin toss**: 49% of 618 decisive matches. In the defensive third, the team that passes more even wins less often (43% [39, 46]), perhaps because a team that is behind keeps the ball at the back for longer (not tested).

**Result 2: the style matrix.**

| Dimension | WSL | Frauen-Bundesliga | Liga F | Serie A | NWSL | League share |
|---|---|---|---|---|---|---|
| Passes per minute of possession | A | = | = | D | = | 10% |
| Share of long passes (32 m or more) | C | = | = | = | = | 1% |
| Share of forward passes (within 45° of straight ahead) | D | = | = | = | = | 3% |
| Forward carry metres per minute of possession | D | = | C | A | = | 14% |
| Share of possession time in fast transitions | D | = | = | A | = | 14% |
| Crosses per 100 final-third passes | D | A | = | = | = | 15% |
| Pressures per minute of opponent possession | = | = | = | D | = | 1% |
| Share of pressures in the attacking third | = | = | = | = | = | 0% |

“League share”: share of the gaps between teams explained by the league (omega squared).

1. **Style mostly belongs to teams**: the league explains 0 to 15% of the gaps, and 28 cells out of 40 show no clear difference.
2. **The WSL is the most recognisable**: more passes per minute of possession, fewer carries, fast transitions, crosses and forward passes.
3. **Serie A is its opposite**: fewer passes, more carries and transitions, and fewer pressures.
4. **High pressing does not set any league apart.**

Files: `results/study6_phases.csv`, `study6_style.csv`, `study6_teams.csv`, `study6_team_matches.csv.gz`. Command: `python scripts/study6_leagues.py` (downloads about 2.3 GB the first time).

**Limits.**
- One season per league; Serie A ends in two pools, so its schedule is unbalanced.
- 40 comparisons at 95%: one or two letters may be due to chance. “=” means “no clear difference”, not “identical”.
- Grades are relative to the five leagues in the study: they would change with others.
- Event data: no speed, no intensity, no off-ball runs.

---

## Study 7 — The big stadium: a good deal for women’s teams?

![Median attendance by club, usual ground and big stadium](figures/study7_big_stadium.png)

**Questions.** In the Women’s Super League, clubs play some matches in the main stadium of their men’s team. (1) How much bigger is the crowd, for the same team and comparable opponents? (2) Does the team keep its home advantage there?

**Data.** Wikipedia pages of the WSL and its clubs, 2018/19 to 2025/26 without 2020/21 (closed doors): 857 matches played, stadium known for 837, attendance known for 96%. Checked against StatsBomb Open Data (four seasons): identical scores on 457 matches; identical type of stadium on 435 of the 438 with a stadium recorded.

**Method** (set before looking at the results; detail in `src/studies/stadium.py`).
- Big stadium: main stadium of the men’s team at that date. The effect is read in the 52 club-seasons (14 clubs) that played in both types of stadium: each team is compared with itself.
- Stands: logarithm of attendance, adjusted for club-season, opponent and weekend. Result: a multiplier.
- Pitch: difference in goals, then in points, adjusted for the strength of both teams in the same season. 95% intervals, errors clustered by club-season.
- When the two clubs’ pages disagree, the home club’s page wins. One stadium corrected by hand: Manchester United – West Ham on 25 March 2023, played at Old Trafford.

**Results.**

| Measure | Effect of the big stadium | 95% CI | Matches (big stadium) |
|---|---|---|---|
| Attendance | ×4.7 | ×3.9 to ×5.7 | 531 (128) |
| Difference in goals | −0.04 | −0.41 to +0.33 | 837 (128) |
| Difference in points | −0.03 | −0.49 to +0.44 | 837 (128) |

1. **Stands: nearly five times the crowd**, with large gaps between clubs: median attendance of 42,319 for Arsenal, 2,261 for Leicester.
2. **Pitch: no visible change, but no proof that there is none.** The interval is wider than the usual home advantage itself (+0.13 goals, from about 0 to +0.27).
3. **The raw comparison is misleading.** Without adjustment, goal difference falls from +0.49 to −0.02 in the big stadium. The reason: the six most-followed clubs make up 64% of opponents in the big stadium, against 43% elsewhere.
4. **Exploratory: the multiplier is falling**, by about 20% per season for the same clubs (×0.80 [0.74, 0.86]). Two possible explanations, not separated here: crowds at the usual ground have grown, and clubs open the big stadium to more matches.

**Robustness.** The multiplier stays between ×4.4 and ×6.2 without Arsenal, without Chelsea, without Leicester, without the matches at a disputed stadium, or by period. No variant shows a clear effect on the pitch.

**Limits.**
- Clubs choose their fixtures: the adjustment covers the opponent and the weekend, not promotion, ticket prices or stakes. The multiplier is not what a match picked at random would gain.
- Announced attendance may count tickets sold or given away, not people present.
- Revenue and the cost of opening the stadium are not measured: the study does not say whether it pays off.
- Everton 2025/26 plays at Goodison Park, the men’s team’s former stadium, counted as the usual ground; without that season, nothing changes.

### After the big stadium: does the crowd come back to the usual ground?

![Crowd at the usual ground before and after the season’s first match in the big stadium](figures/study7_after.png)

**Why.** A record crowd is an event; a habit is what fills a stadium every other week. *Building the Business of Women’s Sport* (The Breakaway, December 2026) argues that a first visit can turn spectators into regulars, without giving a return rate. Attendance figures can test one part of it: does the usual ground fill up more afterwards?

**Method** (set before looking at the results; detail in `src/studies/afterglow.py`). Only matches at the usual ground count: 577 matches, seven completed seasons. “After” starts at the club’s first match of the season in the big stadium. Logarithm of attendance, adjusted for club-season, opponent, month of that season and weekend: each team is compared with itself, and the other clubs show how crowds were moving anyway. 32 club-seasons (11 clubs) have matches on both sides: 108 before, 162 after.

| Crowd at the usual ground, after against before | Multiplier | 95% CI |
|---|---|---|
| All matches after | ×0.90 | ×0.77 to ×1.04 |
| Check: against the crowd expected without the big match | ×0.89 | ×0.74 to ×1.13 |
| First match after | ×0.85 | ×0.73 to ×1.00 |
| Second and third | ×0.87 | ×0.73 to ×1.03 |

1. **No visible rise in the same season.** In simulations on these fixtures, a true 20% rise would have been detected 92% of the time, a 10% rise only 39%.
2. **This is not proof of a fall**: the intervals include “no change”, and the last match before the big one was already a little lower (×0.92 [0.83, 1.03]).
3. **The next season stays open** (exploratory): the usual ground’s crowd grew more after a season with a big-stadium match (×1.26 [0.98, 1.62], 46 pairs of seasons), but this is not clear-cut, and growing clubs are also the ones that open the big stadium.

Same reading without any one of the 11 clubs, without full grounds, by period, and with other ways of adjusting for the calendar and the opponent.

**What it does not say.** Attendance counts people, not who they are: some newcomers may have come back while regulars stayed away. Only a club’s ticketing data can give a true return rate.

Files: `results/study7_results.csv`, `study7_after.csv`, `study7_after_power.csv`, `study7_clubs.csv`, `study7_raw.csv`, `study7_matches.csv` (taken from Wikipedia, CC BY-SA 4.0).

---

## Study 8 — Corners: what can be trusted after one season?

![Reliability of each step of a corner over 22 matches](figures/study8_reliability.png)

**Questions.** Goals from corners are too rare to judge a team. (1) Going back up the chain (first contact, second ball, shot, xG), does any step become reliable within a season? (2) Does a corner played short bring as much as a direct one?

**Data.** StatsBomb Open Data. Women: 1,096 matches, 97 team-seasons, 10,402 corners (WSL 2018/19, 2019/20, 2020/21, 2023/24; Frauen-Bundesliga, Liga F and Serie A 2023/24; NWSL 2023). Men, to check whether the results hold elsewhere: 1,517 matches, 80 team-seasons, 15,482 corners (Premier League, La Liga, Serie A, Ligue 1, 2015/16).

**Definitions** (written before looking at team results; detail in `src/studies/corners.py`). First contact and second ball are not tagged in the data: both are read from the order of events.
- *Direct corner*: in the air, at least 15 yards. *Low corner*: along the ground, straight into the box. *Worked corner*: played short first.
- *First contact*: first real touch within 8 seconds. For a worked corner, first touch after the ball is sent into the box, because its first pass is not contested.
- *Second ball*: when the defence touches the ball first and it stays in play, the team of the next player to touch it, within 8 seconds.
- *Shot, xG, goal*: within 8 seconds of the first contact, before play stops. Several shots are combined into one xG; own goals count.
- The 8-second window and the short-corner rule follow Jaime Oriol Goicoechea, *After the First Touch: What Decides the Second Ball at Set Pieces* (Hudl, 2026), who measured the season reliability of goals scored after the first touch in men’s football.

**Method.** Split-half reliability by team, as in study 1: 200 random splits of the matches, median, Spearman-Brown projection to 22 matches. Each team is measured against its league-season average, so that differences between leagues do not count as reliability. 95% intervals: bootstrap over clubs. Reading: ≥ 0.7 reliable.

### 1. One season shows how a team plays its corners, not what they bring

| Over 22 matches | Women, attack | Women, defence | Men, attack |
|---|---|---|---|
| Share of worked corners | **0.74** [0.60, 0.82] | – | **0.76** [0.67, 0.83] |
| First contact won | 0.54 [0.41, 0.64] | 0.01 [−0.33, 0.28] | 0.34 [0.18, 0.49] |
| Second ball won | 0.12 [−0.29, 0.35] | 0.11 [−0.19, 0.32] | 0.03 [−0.12, 0.21] |
| Shot | 0.44 [0.22, 0.59] | 0.15 [−0.15, 0.34] | 0.32 [0.16, 0.46] |
| xG | 0.42 [0.18, 0.59] | 0.39 [0.12, 0.53] | 0.22 [0.04, 0.35] |
| Goal | 0.11 [−0.32, 0.33] | 0.16 [−0.21, 0.36] | 0.08 [−0.16, 0.28] |

Outcomes: direct corners. Share of worked corners: all corners.

- **No outcome reaches 0.7 in a season**, not even at the top of its interval. The best one, first contact in attack, needs about 43 matches, or two WSL seasons. In the men’s leagues, none reaches it over 38 matches either.
- **Winning the second ball does not show up as a stable team quality** in these data.
- **The choice to play short does**, in women’s and men’s football. It ranges from 1% to 38% of a women’s team’s corners.
- Adding short corners, each read with its own steps, does not make any outcome reliable.
- The number of direct corners per match is reliable in the women’s leagues (0.85) but not in the men’s (0.49).

### 2. Worked corners bring fewer chances than direct ones

![Direct and worked corners: shots, xG and goals](figures/study8_short_corners.png)

| Gap per 100 corners, worked − direct | Women | Men |
|---|---|---|
| Shots | −8.2 [−11.5, −4.7] | −4.1 [−6.1, −2.0] |
| xG | −1.1 [−1.7, −0.5] | −0.6 [−0.9, −0.2] |
| Goals | −1.1 [−2.0, −0.2] | −0.5 [−1.2, +0.4] |

Same team, same score state (behind, level, ahead).

- **Corners taken when leading after the 85th minute are left out**: a third of them are worked, and only 32% of those reach the box, against 71% the rest of the time. They are often meant to keep the ball.
- **Safer? The risk is tiny in both cases.** An opponent’s shot follows within 20 seconds on 0.5% of direct corners in the women’s leagues. Counting chances created minus conceded, direct corners stay ahead: −1.4 xG [−1.9, −0.8] for women, −0.4 [−0.8, 0.0] for men.
- This is a link, not advice: teams choose when to play short, and the opponent’s set-up is not in the data.

### 3. What shapes a corner?

- **Team**: real differences in worked corners (±7 points around 12%), first contact (±5 around 33%) and xG (±0.7 per 100); none can be shown for goals or second balls. The defending team counts nearly as much for xG.
- **League**: almost nothing on shots and xG.
- **Score**: a team that is behind gets a little more xG from a corner (+0.4 per 100 for women [0.1, 0.8], +0.3 for men [0.1, 0.6]); a team that is ahead plays short more often.
- **Style**: possession and high pressing go with more corners and more worked corners. No link could be shown between nine style dimensions and first contact or xG per corner (threshold corrected for 36 tests).
- **Women and men**: more shots (35.6 against 30.2 per 100 corners), xG (3.8 against 2.9) and goals (4.0 against 2.9) in the women’s leagues. The men’s data are from 2015/16 and the women’s from 2018 to 2024, so the period may explain part of the gap.
- **All together**, team, opponent, score and type of corner explain about 1.5% of the differences in xG from one corner to the next (0.6% for men).

### 4. Does it come back the next season?

![Link between one season and the next, for each measure](figures/study8_seasons.png)

**Data.** Three sources, because only the WSL has several seasons in StatsBomb Open Data.
- NWSL 2017–2026: shots, xG and goals from corners per match, from American Soccer Analysis (CC BY-SA 4.0). 1,322 matches, 79 pairs of consecutive seasons, 14 clubs. 2020 is left out (18 matches). 2016 is a check only: half as many shots are tagged “corner” as in later seasons.
- NWSL 2016–2019: corners taken and corners sent into the box, from the `nwslR` package (GPL-3), whose authors collected them from the NWSL website. 445 matches, 27 pairs. Raw data are not republished here.
- WSL 2018/19 to 2020/21: same measures as above, 21 pairs.

**Method** (set before looking at the results; detail in `scripts/study8d_seasons.py`). Each season is a gap to the league average; the result is the correlation between a club’s gap and its gap the next season. Bootstrap over clubs.

| Attack | From one season to the next | Inside a season |
|---|---|---|
| Goals from corners, NWSL | **0.06** [−0.18, 0.22] | 0.15 |
| xG from corners, NWSL | 0.37 [−0.02, 0.62] | 0.51 |
| Shots from corners, NWSL | 0.49 [0.06, 0.74] | 0.58 |
| *xG from everything else, NWSL* | *0.61 [0.40, 0.70]* | *0.72* |
| Corners not sent into the box, NWSL 2016–2019 | −0.26 [−0.49, 0.20] | 0.67 |
| Share of worked corners, WSL | 0.38 [−0.53, 0.71] | 0.78 |
| Corners won per match, NWSL 2016–2019 | 0.65 [0.16, 0.85] | 0.71 |

- **A good season of goals from corners says almost nothing about the next one**, in attack or in defence (0.03 [−0.13, 0.20]).
- **Chances from corners have some memory, less than the rest of the game**: xG and shots carry over in part, and part of that is the team’s general level. Two seasons later, little is left of the xG (0.08 [−0.20, 0.28]).
- **How a team plays its corners describes this season**: no clear link with the next one. A new coach or a new taker could explain it; this was not tested.
- **The first result is confirmed on independent data**: inside a season, goals from corners are far from reliable in the NWSL too (0.15), xG more so (0.51), still under 0.7.

**Robustness.** Same reading with 5- and 12-second windows, with at least 60 corners per team, and in the WSL and the other leagues taken apart. For worked corners, same reading with an identical 20-second clock for every corner. A single model with team, opponent, score and end of match gives the same gaps (goals, women: −0.9 [−2.0, +0.1], less certain).

**Limits.**
- Team measures, not player measures; squads and coaches change within and between seasons.
- First contact and second ball are deduced, not observed. In 3.6% of direct corners, both teams touch the ball within 0.15 seconds.
- First contact in the WSL moves from 42% in 2018/19 to 29% in 2019/20: the way events were recorded may have changed. Reliability compares teams within a season, so it does not depend on it.
- The 2019/20 WSL season was cut short. Penalties won on corners are not counted.
- About 14 short corners per team and season: no reliability for short corners alone.

Files: `results/study8_reliability.csv`, `study8_women_men_reliability.csv`, `study8_all_corners.csv`, `study8_checks.csv`, `study8_risk.csv`, `study8_keep.csv`, `study8_influence_*.csv`, `study8_one_model.csv`, `study8_seasons.csv`, `study8_nwsl_team_seasons.csv` (from American Soccer Analysis, CC BY-SA 4.0); one row per corner (women) in `study8_corners.csv.gz`.

---

## Study 9 — Defensive actions: count them or value them?

![Reliability of defensive actions, counted and valued, in eight league seasons](figures/study9_reliability.png)

**Question.** Study 1 showed that defensive actions need far more minutes than passes before they describe a player. A clearance on the line is worth more than one in midfield: if each action is given a value, does the measure become reliable sooner?

**Short answer.** No. In each of the eight league seasons, the plain number of actions is more reliable than their value.

**Data.** StatsBomb Open Data: WSL 2018/19, 2019/20, 2020/21 and 2023/24, Frauen-Bundesliga, Liga F and Serie A 2023/24, NWSL 2023. 1,096 matches, 1,106 player-seasons of at least 900 minutes, goalkeepers left out. **The French league is missing**: there are no open event data for it.

**Method** (set before looking at the results).
1. *Actions*: tackles, interceptions, ball recoveries, clearances and blocks, when the opponent was on the ball just before. Pressures are left out: they are already reliable in about 300 minutes (study 1) and would outweigh everything else.
2. *Model*: the chance that the team on the ball scores, and that it concedes, within the next 10 ball actions. Each league is valued by a model trained on the other competitions only. On average it predicts 1.27% to 1.41% depending on the league, against 1.30% to 1.43% observed in xG.
3. *Four measures on the same actions*: number per 90; number per 30 minutes of opponent possession; **danger stopped** per 90 (the opponent’s chance of scoring just before); **net value** per 90 (what the action changes in the chances to score and concede, in the spirit of [VAEP](https://github.com/ML-KULeuven/socceraction)). Main comparison: number against net value.
4. *Reliability*: matches of each player split at random into two halves, 200 times; correlation between halves, brought to a full season (Spearman-Brown). Each player is compared with the same role (centre-back, full-back, midfielder, forward) in the same league and season. 95% intervals by bootstrap over players.
5. *Control*: net values shuffled between actions of the same type. This is what the number of actions gives once noise is added, with no information on the player.

### 1. All leagues together

![Minutes needed to reach a reliability of 0.7](figures/study9_minutes.png)

| Per 90, same role | Reliability over a season | Minutes for 0.7 |
|---|---|---|
| **Number of actions** | **0.81** [0.79, 0.83] | **840** [750, 980] |
| Number, adjusted for opponent possession | 0.79 [0.77, 0.81] | 960 [850, 1,100] |
| Danger stopped | 0.73 [0.69, 0.76] | 1,330 [1,160, 1,620] |
| **Net value** | **0.44** [0.37, 0.51] | **4,580** [3,490, 6,270] |
| *Net values shuffled at random* | *0.37 [0.33, 0.41]* | *6,080* |

- **The net value of a player’s actions needs about five times more minutes** than their number: more than two full 22-match seasons.
- **It says little beyond the number.** The average value of one action hardly repeats (0.17 [0.07, 0.26]), and shuffled values do nearly as well.
- **Why.** Ten per cent of the actions carry about half of the value, and what follows an action also depends on team-mates, opponents and luck.
- **Danger stopped** does better than net value: it depends on where the action happens, not on what follows. It is still behind the number.

### 2. Between seasons and between leagues

| League season | Players | Number | Net value | Number, over 1,000 minutes |
|---|---|---|---|---|
| WSL 2018/19 | 113 | 0.79 [0.74, 0.84] | 0.54 [0.39, 0.64] | 0.72 [0.66, 0.78] |
| WSL 2019/20 (stopped early) | 99 | 0.79 [0.73, 0.85] | 0.59 [0.40, 0.69] | 0.76 [0.70, 0.83] |
| WSL 2020/21 | 135 | 0.78 [0.73, 0.84] | 0.38 [0.19, 0.49] | 0.71 [0.65, 0.78] |
| WSL 2023/24 | 140 | 0.80 [0.75, 0.85] | 0.47 [0.23, 0.66] | 0.73 [0.67, 0.80] |
| Frauen-Bundesliga 2023/24 | 131 | 0.86 [0.82, 0.89] | 0.56 [0.43, 0.69] | 0.80 [0.76, 0.84] |
| Liga F 2023/24 | 226 | 0.83 [0.79, 0.86] | 0.29 [0.10, 0.43] | 0.73 [0.68, 0.77] |
| Serie A 2023/24 | 130 | 0.83 [0.77, 0.87] | 0.32 [0.12, 0.49] | 0.75 [0.68, 0.80] |
| NWSL 2023 | 132 | 0.76 [0.67, 0.81] | 0.23 [−0.10, 0.38] | 0.67 [0.56, 0.73] |

- **The number is stable from one WSL season to another** (0.78 to 0.80) and passes 0.7 in every league. The net value never does, and moves a lot: 0.23 to 0.59.
- At equal minutes, the leagues are close for the number (0.67 to 0.80); the Frauen-Bundesliga is the highest and the NWSL the lowest.
- **From one season to the next** (WSL, 120 pairs, 82 players): number 0.58 [0.40, 0.72], net value 0.35 [0.08, 0.56]. Same order, but the gap is not proven here ([−0.48, 0.01]).

### 3. Checks

- Same reading for each role, with 600 or 1,500 minutes, with each team’s level removed, with a model that only knows where the ball is (net value 0.53), and with every action kept, own team on the ball included.
- Added after the main result: with half of a player’s matches, **the number of actions announces the net value of the other half better than the net value itself** (0.36 against 0.28, gap [0.03, 0.12]).

### 4. Reliable, but is it right?

![Defenders selected for a major tournament compared with the others, for each measure](figures/study9_right_measure.png)

A measure can repeat and still say nothing about quality. There is no perfect reference for “defends well”, so two criteria were set before looking at the results, on seven measures: the four above and three aimed at quality.
- *Actions against expected*: her actions compared with what other players in the same position make when facing the same number of opponent balls in the same zones (an idea close to Hudl StatsBomb’s Defensive Responsibility, not their model).
- *Dribbled past*, per 30 minutes of opponent possession.
- *Danger allowed in her zone*: what opponents add to their chance of scoring in the zones her position usually covers, against the league average.

**Criterion 1, selection.** 329 player-seasons of centre-backs and full-backs from qualified countries (277 players), 56 of them followed by a selection for the next World Cup or Euro (47 players); same country, tournament and role. Gap between selected and other players, in standard deviations.
**Criterion 2, team.** 97 team-seasons: link between the measure in half of the matches and the xG conceded in the other half, at equal opponent possession.

| Measure | Selected against others | Same, strength of the club removed | Link with xG conceded | Points the right way on both? |
|---|---|---|---|---|
| Number of actions | **−0.45** [−0.69, −0.20] | 0.08 [−0.22, 0.37] | +0.18 [0.03, 0.33] | No |
| Number, adjusted for possession | +0.53 [0.26, 0.82] | 0.05 [−0.31, 0.39] | +0.21 [0.05, 0.36] | No |
| Danger stopped | −1.02 [−1.25, −0.81] | −0.03 [−0.27, 0.23] | +0.34 [0.17, 0.47] | No |
| Net value | −0.67 [−0.93, −0.44] | 0.09 [−0.19, 0.39] | +0.17 [0.01, 0.34] | No |
| **Actions against expected** | **+1.30** [0.93, 1.68] | 0.17 [−0.13, 0.47] | **−0.27** [−0.42, −0.10] | **Yes** |
| Dribbled past (less is better) | −0.28 [−0.56, 0.01] | −0.03 [−0.38, 0.31] | +0.36 [0.21, 0.47] | Yes |
| Danger allowed (less is better) | −0.41 [−0.72, −0.06] | 0.17 [−0.23, 0.59] | +0.23 [0.09, 0.31] | Yes, but reliability 0.01 for a player |
| *Control: progressive passes* | *+1.39 [1.03, 1.72]* | *0.21 [−0.13, 0.53]* | *−0.52 [−0.62, −0.41]* | |

- **Making more defensive actions is not a sign of a better defender.** Selected defenders make fewer of them, and teams that make more concede more. Net value and danger stopped have the same defect: they grow with the danger a team faces.
- **The best candidate compares her actions with what her zones ask for.** It points the right way in all five leagues on both criteria, and it is reliable (0.80 over a season).
- **None of them is shown to separate a player from her club.** Once the strength of the club is removed, every gap disappears, even for the passes used as a control. The same holds between defenders of the same club (107 players, added afterwards). Smaller gaps, up to about 0.5 standard deviation, cannot be ruled out.
- xG conceded while a player is on the pitch was tried first: once her team is taken into account, nothing repeats. It cannot be used to judge a player.

**For a staff.** Do not rank defenders by their number of actions. Use it to describe a role and a workload; to compare players, start from actions against expected in their zones, read the club’s level next to it, and finish on video.

**Limits.** Selection judges the whole player (attack, reputation, club), not only her defending, and it leans on few players in some leagues (4 selected defenders in Liga F and in the NWSL). The measures against expected favour teams that dominate; equal possession only corrects part of it. Events do not see what was prevented (position, dissuasion). This is one value model among others; richer data (tracking) could do better. One season per league outside the WSL. Two halves of the same season share the same team and coach.

**Related work.** Bischofberger, Ma et al., “Blame is easier than praise” (arXiv 2606.19931), compare defensive measures from tracking data, including the Frauen-Bundesliga 2023/24. Merhej et al. (arXiv 2106.01786) value tackles and interceptions by the threat they stop, close to “danger stopped” here. Decroos et al. introduced VAEP.

Files: `results/study9_reliability.csv`, `study9_next_season.csv`, `study9_best_guess.csv`, `study9_leagues.csv`, `study9_model.csv`, `study9b_reliability.csv`, `study9b_selection.csv`, `study9b_team.csv`.

---

## Study 10 — When a player changes club, which statistics follow her?

![Share of the gap between her old and new teammates found in her own numbers](figures/study10_share_taken.png)

**Question.** Study 1 says that most per-90 statistics repeat over a season, but not whether they describe the player or her team. Study 9 ended on the same doubt. A player seen in two teams helps to answer: what is hers should follow her.

**Short answer.** On passes and carries, a player who moves mostly takes the level of her new team. Dribbles, tackles, interceptions and duels are different: teammates hardly look alike on them, so there is no team level to take. I had announced that passing and carrying would follow the player better than defending: **this is not confirmed**.

**Data.** StatsBomb Open Data, every open women’s competition: 9 league seasons (WSL ×4, NWSL ×2, Frauen-Bundesliga, Liga F, Serie A) and 4 tournaments (World Cup 2019 and 2023, Euro 2022 and 2025); 1,310 matches. Clubs are matched by identifier, because some change name during a season. **The French league is missing.**

**Method** (set before looking at the results).
1. *Statistics*: the 24 of study 1 and five defensive measures of study 9, all reported. Each one is a gap to the same role (centre-back, full-back, midfielder, forward) in the same competition.
2. *Main test, the share taken from the new team*: 107 players and 194 pairs of seasons in two clubs, at least 600 minutes in each. How much of the change of level between her old and new teammates shows up in her own numbers? **0: the statistic stays hers. 1: she takes the level of the team.** Noise is removed by comparing different matches (random halves) and different teammates (random groups), 100 times.
3. *Second test*: players who stayed (255 pairs) against players who left (189), weighted to have the same time between the two seasons, by family of statistics (Holm correction over five).
4. *Third test*: club season (900 minutes) against the tournament that follows (180 minutes), 131 players.
5. 95% intervals by bootstrap over players.

Why the second test is not the main one: on simulated data with the real pairs, it would see a team effect of 20% only 23 times out of 100.

### 1. Passes and carries mostly take the level of the new team

The share only makes sense when teammates look alike. *Teammates alike* is the part of the true differences between players that teammates have in common.

| Per 90, same role | Teammates alike | Share taken from the new team |
|---|---|---|
| **Completed passes** | 0.67 | **0.82** [0.67, 0.98] |
| Carries | 0.65 | 0.72 [0.55, 0.91] |
| Passes attempted | 0.61 | 0.70 [0.53, 0.87] |
| Progressive passes | 0.47 | 0.51 [0.27, 0.77] |
| Defensive actions against expected | 0.45 | 0.87 [0.59, 1.21] |
| Danger stopped | 0.42 | 0.92 [0.56, 1.26] |
| Net defensive value | 0.30 | 0.88 [0.28, 1.69] |
| xG (non-penalty) | 0.28 | 0.98 [0.47, 1.55] |
| Shot assists | 0.25 | 0.73 [0.16, 1.36] |
| Shots (non-penalty) | 0.22 | 0.55 [0.08, 1.12] |
| Passes into the box | 0.20 | 0.47 [−0.10, 1.05] |
| Pressures 0.14, clearances 0.18, progressive carries 0.17 | below 0.20 | too uncertain to read |
| Dribbles, tackles, interceptions, recoveries, blocks, aerial duels, fouls, ball losses, long passes, crosses | below 0.10 | no team level to take |

- **In plain numbers.** The third of the moves towards the teams with the highest passing level: +9.8 completed passes per 90 against the same role, and 85% of the players go up. The third towards the lowest: −8.2, and 18% go up. For tackles, the difference between the two thirds is under 0.4 per 90.
- **Progressive passes keep more of the player** than completed passes do: about half.
- **The best defensive candidate of study 9 belongs largely to the club.** Actions against expected were the most promising measure; nearly nine tenths of the gap between clubs shows up in the player who moves. This fits what study 9 found: no measure separates a player from her club.
- The reading limit of 0.20 was chosen after seeing the results. The full table is in `results/study10_share_taken.csv`.

### 2. Stayed or left

![Link between two seasons, for players who stayed and players who left](figures/study10_stayed_left.png)

| Family | Stayed | Left | Gap | Holm p | Club against national team |
|---|---|---|---|---|---|
| Carrying | 0.87 [0.75, 0.98] | 0.64 [0.55, 0.73] | **0.23** [0.08, 0.37] | 0.008 | 0.63 [0.54, 0.74] |
| Passing | 0.76 [0.67, 0.83] | 0.59 [0.46, 0.69] | **0.17** [0.06, 0.32] | 0.046 | 0.69 [0.57, 0.80] |
| Attacking | 0.82 [0.74, 0.90] | 0.64 [0.48, 0.78] | 0.19 [0.04, 0.35] | 0.061 | 0.63 [0.46, 0.87] |
| Duels and fouls | 0.82 [0.71, 0.95] | 0.70 [0.60, 0.80] | 0.12 [−0.02, 0.26] | 0.19 | 0.83 [0.70, 0.99] |
| Defending | 0.72 [0.60, 0.84] | 0.65 [0.55, 0.73] | 0.08 [−0.07, 0.22] | 0.27 | 0.72 [0.58, 0.91] |

- **A clear loss after a move for carrying and passing**; not proven for the others. A larger sample could change that for attacking.
- **After a move, the families end up close to each other** (0.59 to 0.70). Defending against passing and carrying: 0.03 [−0.08, 0.15]. No family is shown to travel better than another.
- A move does not erase a player: about 0.6 to 0.7 of the profile is still there, and the same order of magnitude holds with the national team.

### 3. Checks

- **Placebo**: with teammates taken from other clubs of the same leagues, the share falls to about 0 (−0.08 for completed passes).
- **Same reading** (completed passes and carries, or their families) with the same role in both clubs, 900 or 450 minutes, moves within the same league, three years at most, one move per player. Moves to another league (42 pairs) are too few to conclude.
- **Added after the results.** *Players who stayed while their team changed* have not chosen a new club: the share is 1.00 [0.57, 1.40] for completed passes and 0.90 [0.26, 1.51] for carries. *WSL only*, since nearly all players who stayed are in the WSL: the gap between stayed and left is at least as large (passing 0.25 [0.10, 0.41], carrying 0.25 [0.09, 0.42]).
- A plain regression written separately, without any noise correction, gives 0.80 for completed passes, 0.72 for carries and 0.47 for progressive passes.

**For recruitment.** Read passing and carrying volumes together with the level of the club they come from: a large part of them will not travel. Compare them with the numbers of her teammates before comparing them with those of another player. On dribbles, tackles and duels the club’s level says little, which does not make them certain: they also move from one season to the next.

**Limits.** Players who move are not drawn at random: a player who improves may join a stronger team, and part of the share taken could come from there; the check on players who stayed goes against it, without ruling it out. One mover in four changes role. Many moves are three years apart or more, with possible clubs in between. The team level is measured on teammates of all roles. The 95% intervals are wide for a single statistic. Tournaments are short (about 300 minutes per player) and opponents uneven. This describes volumes and styles, not quality.

**Related work.** SkillCorner (2023) made the comparison for the off-ball runs of centre-forwards in 30 competitions, players who stayed against players who moved. Franks et al. (arXiv 1609.09830) set the framework to separate signal, stability and noise in sports metrics. *Transfer Portal* (arXiv 2201.11533) and Shaikh (doi 10.1177/22150218261481583) forecast performance after a transfer. Thanks to Alex Marin Felices, whose reply started this study.

Files: `results/study10_share_taken.csv`, `study10_team_level.csv`, `study10_thirds.csv`, `study10_stayed_left.csv`, `study10_national_team.csv`, `study10_announced.csv`, `study10_placebo.csv`, `study10_pairs.csv`.
