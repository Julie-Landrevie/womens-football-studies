#!/bin/bash
# Study 8, part 4: shots and xG of every NWSL team, match by match, all shots then shots from corners.
# Source: public API of American Soccer Analysis (https://app.americansocceranalysis.com). Writes data/corners_nwsl.csv.
#   bash scripts/study8d_fetch_nwsl.sh
set -u
cd "$(dirname "$0")/.." && mkdir -p data
API="https://app.americansocceranalysis.com/api/v1/nwsl"; TMP="$(mktemp -d)"
get() { curl -sS -f -m 60 --retry 3 "$1" -o "$2" || echo "[]" > "$2"; sleep 1; }
get "$API/teams" "$TMP/teams.json"
for y in $(seq 2016 2026); do
  Q="$API/teams/xgoals?season_name=$y&stage_name=Regular%20Season&split_by_games=true"
  get "$Q" "$TMP/all_$y.json"; get "$Q&shot_pattern=Corner" "$TMP/corner_$y.json"
done
python3 - "$TMP" data/corners_nwsl.csv <<'PY'
import csv, json, sys
tmp, out = sys.argv[1:]
names = {t["team_id"]: t["team_abbreviation"] for t in json.load(open(f"{tmp}/teams.json"))}
cols = ["game_id", "team_id", "shots_for", "shots_against", "goals_for", "goals_against", "xgoals_for", "xgoals_against"]
rows = [[y, s, names.get(e["team_id"], "")] + [e[c] for c in cols]
        for y in range(2016, 2027) for s in ("all", "corner") for e in json.load(open(f"{tmp}/{s}_{y}.json"))]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["season", "shots", "team"] + cols)
    w.writerows(rows)
print(len(rows), "rows written in", out)
PY
rm -rf "$TMP"
