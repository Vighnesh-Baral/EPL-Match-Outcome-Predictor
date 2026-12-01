"""Strict validation, standings derivation and regression guards for ingested data."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import TEAMS_2026_27

EXPECTED_FIXTURES = 380


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_fixtures(fx: pd.DataFrame, clubs=TEAMS_2026_27) -> Report:
    r = Report()
    clubs = set(clubs)
    if len(fx) != EXPECTED_FIXTURES:
        r.errors.append(f"Expected {EXPECTED_FIXTURES} fixtures, found {len(fx)}.")
    found = set(fx["HomeTeam"]) | set(fx["AwayTeam"])
    if found != clubs:
        r.errors.append(f"Club mismatch. Missing={sorted(clubs - found)}; unexpected={sorted(found - clubs)}")
    if (fx["HomeTeam"] == fx["AwayTeam"]).any():
        r.errors.append("A fixture has the same home and away club.")
    if fx.duplicated(["HomeTeam", "AwayTeam"]).any():
        r.errors.append("Duplicate home/away pairings (each ordered pairing must occur exactly once).")
    if "fixture_id" in fx and fx["fixture_id"].notna().any() and fx["fixture_id"].duplicated().any():
        r.errors.append("Duplicate fixture ids.")
    if not r.errors:
        home = fx["HomeTeam"].value_counts().reindex(sorted(clubs), fill_value=0)
        away = fx["AwayTeam"].value_counts().reindex(sorted(clubs), fill_value=0)
        if not ((home == 19).all() and (away == 19).all()):
            r.errors.append("Every club must have exactly 19 home and 19 away fixtures.")
    done = fx["Finished"]
    if (done & (fx["FTHG"].isna() | fx["FTAG"].isna())).any():
        r.errors.append("A finished fixture has no score.")
    if (~done & (fx["FTHG"].notna() | fx["FTAG"].notna())).any():
        r.errors.append("An unfinished fixture carries a score.")
    if (fx[["FTHG", "FTAG"]].dropna() < 0).any().any():
        r.errors.append("Negative score found.")
    unscheduled = int((fx["Matchday"] == 0).sum())
    if unscheduled:
        r.warnings.append(f"{unscheduled} fixture(s) have no matchday (postponed or unscheduled).")
    per_md = fx[fx["Matchday"] > 0].groupby("Matchday").size()
    odd = per_md[per_md != 10]
    if len(odd):
        r.warnings.append(f"Matchdays without exactly 10 fixtures: {odd.to_dict()} (blank/double gameweeks or reschedules).")
    r.info.update(fixtures=int(len(fx)), finished=int(done.sum()), unscheduled=unscheduled)
    return r


def validate_players(players: pd.DataFrame, clubs=TEAMS_2026_27) -> Report:
    r = Report()
    if players["player_id"].duplicated().any():
        r.errors.append("Duplicate player ids.")
    if set(players["Club"].dropna()) != set(clubs) or players["Club"].isna().any():
        r.errors.append("Players do not map to exactly the 20 configured clubs.")
    if (players["Position"] == "UNK").any():
        r.errors.append("Players with unknown position codes.")
    if len(players) < 400:
        r.errors.append(f"Implausibly small player table ({len(players)} rows).")
    if not r.errors:
        per = players.groupby(["Club", "Position"]).size().unstack(fill_value=0)
        if (per["GK"] < 2).any():
            r.errors.append(f"Clubs with fewer than 2 goalkeepers: {per.index[per['GK'] < 2].tolist()}")
        if ((per["DEF"] < 5) | (per["MID"] < 5) | (per["FWD"] < 2)).any():
            r.warnings.append("Some clubs have unusually thin outfield squads.")
    r.info.update(players=int(len(players)))
    return r


def build_standings(fx: pd.DataFrame, clubs=TEAMS_2026_27) -> pd.DataFrame:
    """Table derived only from finished fixtures: Pts, then GD, then GF, then name."""
    done = fx[fx["Finished"]].sort_values(["Kickoff", "fixture_id"] if "fixture_id" in fx else ["Kickoff"], kind="stable")
    rows = {c: {"MP": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0, "form": []} for c in clubs}
    for m in done.itertuples(index=False):
        for team, gf, ga in ((m.HomeTeam, m.FTHG, m.FTAG), (m.AwayTeam, m.FTAG, m.FTHG)):
            t = rows[team]
            t["MP"] += 1
            t["GF"] += int(gf)
            t["GA"] += int(ga)
            res = "W" if gf > ga else "D" if gf == ga else "L"
            t[res] += 1
            t["form"].append(res)
    table = pd.DataFrame([{"Squad": c, **{k: v for k, v in d.items() if k != "form"}, "Last 5": " ".join(d["form"][-5:])}
                          for c, d in rows.items()])
    table["GD"] = table["GF"] - table["GA"]
    table["Pts"] = 3 * table["W"] + table["D"]
    table["Pts/MP"] = (table["Pts"] / table["MP"].replace(0, np.nan)).round(2)
    table = table.sort_values(["Pts", "GD", "GF", "Squad"], ascending=[False, False, False, True]).reset_index(drop=True)
    table.insert(0, "Rk", np.arange(1, len(table) + 1))
    return table


def validate_standings(table: pd.DataFrame, clubs=TEAMS_2026_27) -> Report:
    r = Report()
    if len(table) != 20 or set(table["Squad"]) != set(clubs):
        r.errors.append("Standings must contain exactly the 20 configured clubs.")
        return r
    if not (table["W"] + table["D"] + table["L"] == table["MP"]).all():
        r.errors.append("W+D+L does not equal MP.")
    if table["GF"].sum() != table["GA"].sum():
        r.errors.append("Total goals for does not equal total goals against.")
    if table["W"].sum() != table["L"].sum():
        r.errors.append("Total wins does not equal total losses.")
    if (table["MP"] > 38).any():
        r.errors.append("A club has more than 38 matches played.")
    if int(table["MP"].sum()) % 2:
        r.errors.append("Total matches played is odd (each match involves two clubs).")
    return r


def guard_against_regression(new: pd.DataFrame, previous: pd.DataFrame | None) -> Report:
    """A complete standings table may never be replaced by an older or partial one."""
    r = Report()
    if previous is None or previous.empty:
        return r
    merged = new.merge(previous[["Squad", "MP"]], on="Squad", suffixes=("", "_old"))
    if len(merged) != 20:
        r.errors.append("Regression guard: club coverage differs from the previous snapshot.")
        return r
    behind = merged[merged["MP"] < merged["MP_old"]]
    if len(behind):
        r.errors.append("Regression guard: new standings have fewer matches played than the retained snapshot for "
                        f"{behind['Squad'].tolist()}. The last valid snapshot was kept.")
    return r


def compare_results(primary: pd.DataFrame, secondary: pd.DataFrame, max_conflicts: int = 3) -> Report:
    """Cross-check finished scores of two sources on the pairings both contain."""
    r = Report()
    a = primary[primary["Finished"]][["HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
    b = secondary[secondary["Played"]][["HomeTeam", "AwayTeam", "FTHG", "FTAG"]] if "Played" in secondary else secondary
    both = a.merge(b, on=["HomeTeam", "AwayTeam"], suffixes=("_a", "_b"))
    conflicts = both[(both["FTHG_a"] != both["FTHG_b"]) | (both["FTAG_a"] != both["FTAG_b"])]
    r.info.update(compared=int(len(both)), conflicts=int(len(conflicts)))
    if len(conflicts) > max_conflicts:
        r.errors.append(f"{len(conflicts)} score conflicts between sources (max tolerated {max_conflicts}).")
    elif len(conflicts):
        r.warnings.append(f"{len(conflicts)} score conflict(s) between sources: "
                          f"{conflicts[['HomeTeam', 'AwayTeam']].values.tolist()}")
    return r
