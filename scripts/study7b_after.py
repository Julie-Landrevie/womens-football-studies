"""Study 7, part 2 — After a match in the big stadium, do more people come to the usual ground?
Reads results/study7_matches.csv. Outputs: results/study7_after.csv, study7_after_power.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studies import afterglow as A  # noqa: E402

RES = ROOT / "results"


def main():
    d = pd.read_csv(RES / "study7_matches.csv")
    u = A.usual_ground(d)
    rows = [{"analysis": "Main", **A.after_effect(u)}, {"analysis": "Expected crowd without the big match", **A.imputed_effect(u)}]
    rows += [{"analysis": f"Shape: {r.pop('moment')}", **r} for r in A.shape(u)]
    i = A.informative(u)
    two = u.groupby("cs").after.transform(lambda a: min(a.sum(), (~a).sum())) >= 2
    v = {"Without full grounds": u[~u.full], "Two matches or more on each side": u[~i | two], "2018/19 to 2021/22": u[u.season <= 2021],
         "2022/23 to 2025/26": u[u.season >= 2022], **{f"Without {c}": u[u.home != c] for c in sorted(u.home[i].unique())}}
    rows += [{"analysis": k, **A.after_effect(x)} for k, x in v.items() if A.informative(x).any()]
    rows.append({"analysis": "Next season (exploratory)", **A.next_season(u)})
    r = pd.DataFrame(rows)
    r.round(4).to_csv(RES / "study7_after.csv", index=False)
    print(r.round(2).to_string(index=False))
    w = A.power(u)
    w.round(4).to_csv(RES / "study7_after_power.csv", index=False)
    print(w.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
