#!/usr/bin/env python3
"""Keeper metrics per setup from ab_match traces (host side, stdlib only).

  python3 tools/strategy/keeper_stats.py results/DIR nokick kick claim20 [--keeper robot_01] [--opponent robot_05]
                                         [--json OUT.json]

For each TAG it reads every `<DIR>/<TAG>_<n>.trace.jsonl` (ab_match.py, PLAYING rows only) and prints a markdown
table; `--json` writes the same numbers as a list (one dict per setup) that `grid_compare.py --stats` renders.

Definitions:
  episode   a run of keeper decisions clear_chase / clear_adjust / kick_prepare / auto_visual_kick, gaps <= 0.5 s merged
  tries     episodes; kicks = episodes with an auto_visual_kick
  lost      the opponent got within 0.6 m of the ball before the episode's first kick ("opponent first")
  cleared   a kicked episode whose ball got >= 2 m further from our goal (from where it was at the kick) within 3 s
            after the episode, and no goal followed (episodes without a kick never count as cleared)
  conceded  a goal against within max(8 s, episode + 3 s) of the episode start
  off arc   share of play time inside an episode; goals while off arc: goals against during an episode (+ 3 s)
Our goal side comes from the keeper's first x.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

# adult_size field: 14 x 9 m, penalty area 3 m deep x 6 m wide (half width 3 m)
HALF_LENGTH = 7.0
PENALTY_DEPTH = 3.0
PENALTY_HALF_WIDTH = 3.0

GO = {"clear_chase", "clear_adjust", "kick_prepare", "auto_visual_kick"}
KICK = "auto_visual_kick"
MERGE_GAP = 0.5        # s, decisions closer than this are one episode
LOST_DIST = 0.6        # m, opponent this close to the ball = lost
CLEAR_GAIN = 2.0       # m further from our goal
CLEAR_WINDOW = 3.0     # s after the episode
DT = 0.1               # s per trace row


def load_rows(path) -> list[dict]:
    """PLAYING rows of a trace file."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("state") == "PLAYING":
            rows.append(r)
    return rows


def robot(row: dict, name: str) -> dict | None:
    return next((x for x in row["robots"] if x.get("robot") == name), None)


def find_episodes(rows: list[dict], keeper: str) -> list[dict]:
    """[{t0, t1, i0, i1}]: runs of GO decisions, gaps <= MERGE_GAP merged."""
    eps: list[dict] = []
    cur = None
    for i, r in enumerate(rows):
        k = robot(r, keeper)
        if not k or k.get("decision") not in GO:
            continue
        if cur and r["t"] - cur["t1"] <= MERGE_GAP + 1e-6:   # t jitters around 0.1 s steps
            cur["t1"], cur["i1"] = r["t"], i
        else:
            cur = {"t0": r["t"], "t1": r["t"], "i0": i, "i1": i}
            eps.append(cur)
    return eps


def goal_times(rows: list[dict], team: str) -> list[float]:
    return [rows[i]["t"] for i in range(1, len(rows))
            if rows[i]["score"][team] > rows[i - 1]["score"][team]]


def grade_episode(rows, ep, keeper, opponent, dgoal, goals) -> dict:
    seg = rows[ep["i0"]:ep["i1"] + 1]
    kicks = [r["t"] for r in seg if robot(r, keeper)["decision"] == KICK]
    lost = False
    for r in seg:
        if kicks and r["t"] >= kicks[0]:
            break
        o = robot(r, opponent)
        if o and math.hypot(o["x"] - r["ball"]["x"], o["y"] - r["ball"]["y"]) < LOST_DIST:
            lost = True
            break
    dur = ep["t1"] - ep["t0"]
    conceded = any(ep["t0"] <= g <= ep["t0"] + max(8.0, dur + 3.0) for g in goals)
    cleared = False
    if kicks:
        b0 = dgoal(next(r for r in seg if r["t"] >= kicks[0])["ball"])
        after = [r for r in rows if ep["t1"] <= r["t"] <= ep["t1"] + CLEAR_WINDOW]
        cleared = bool(after) and max(dgoal(r["ball"]) for r in after) - b0 >= CLEAR_GAIN and not conceded
    return {"dur": dur + DT, "kick": bool(kicks), "ttk": (kicks[0] - ep["t0"]) if kicks else None,
            "kick_dur": (kicks[-1] - kicks[0] + DT) if kicks else None,
            "lost": lost, "conceded": conceded, "cleared": cleared}


def analyse(path, keeper="robot_01", opponent="robot_05") -> dict | None:
    """Metrics of one match trace; None when it has no PLAYING rows (or no keeper in it)."""
    rows = load_rows(path)
    k0 = robot(rows[0], keeper) if rows else None
    if not k0:
        return None
    side = -1.0 if k0["x"] < 0 else 1.0
    gx = side * HALF_LENGTH
    opp_team = "away" if k0.get("team") == "home" else "home"

    def dgoal(b):
        return math.hypot(b["x"] - gx, b["y"])

    def in_box(b):
        return abs(b["x"] - gx) <= PENALTY_DEPTH and abs(b["y"]) <= PENALTY_HALF_WIDTH and side * b["x"] <= HALF_LENGTH

    goals = goal_times(rows, opp_team)
    eps = find_episodes(rows, keeper)
    graded = [grade_episode(rows, e, keeper, opponent, dgoal, goals) for e in eps]
    return {"play": len(rows) * DT, "goals": rows[-1]["score"][opp_team],
            "box": DT * sum(1 for r in rows if in_box(r["ball"])),
            "eps": graded, "eng": sum(g["dur"] for g in graded),
            "goals_off_arc": sum(1 for g in goals if any(e["t0"] <= g <= e["t1"] + CLEAR_WINDOW for e in eps))}


def _median(xs):
    return statistics.median(xs) if xs else float("nan")


def summarise(tag: str, matches: list[dict]) -> dict:
    """One setup's numbers from its analysed matches."""
    play = sum(m["play"] for m in matches)
    goals = sum(m["goals"] for m in matches)
    eps = [e for m in matches for e in m["eps"]]
    kicked = [e for e in eps if e["kick"]]
    return {
        "setup": tag, "matches": len(matches), "play_min": play / 60,
        "goals": goals, "goals_per_5min": goals / (play / 300) if play else float("nan"),
        "per_match": [m["goals"] for m in matches],
        "box_pct": 100 * sum(m["box"] for m in matches) / play if play else float("nan"),
        "engaged_pct": 100 * sum(m["eng"] for m in matches) / play if play else float("nan"),
        "episodes": len(eps), "kicks": len(kicked),
        "kick_rate": 100 * len(kicked) / len(eps) if eps else float("nan"),
        "cleared": sum(e["cleared"] for e in eps), "lost": sum(e["lost"] for e in eps),
        "conceded_eps": sum(e["conceded"] for e in eps),
        "goals_while_engaged": sum(m["goals_off_arc"] for m in matches),
        "ttk_med": _median([e["ttk"] for e in kicked]),
        "kick_dur_med": _median([e["kick_dur"] for e in kicked]),
        "ep_dur_med": _median([e["dur"] for e in eps]),
    }


def tag_files(folder: Path, tag: str) -> list[Path]:
    """<tag>_<n>.trace.jsonl only: not ab_match's <tag>_<timestamp> reruns, not other tags sharing the prefix."""
    pat = re.compile(rf"^{re.escape(tag)}_\d+\.trace\.jsonl$")
    return sorted(f for f in Path(folder).glob(f"{tag}_*.trace.jsonl") if pat.match(f.name))


def collect(folder: Path, tag: str, keeper: str, opponent: str) -> dict | None:
    matches = []
    for f in tag_files(folder, tag):
        m = analyse(f, keeper, opponent)
        if m is None:
            print(f"warning: {f.name} has no PLAYING rows, skipped", file=sys.stderr)
        else:
            matches.append(m)
    return summarise(tag, matches) if matches else None


def _num(x, fmt):
    return "-" if x != x else fmt.format(x)


HEADER = ["setup", "matches", "play min", "goals against (per match)", "per 5 min", "ball in box %",
          "keeper off arc %", "tries -> kicks", "cleared", "opponent first", "goals while off arc",
          "median time to kick", "median kick length"]


def table_row(r: dict) -> list[str]:
    return [r["setup"], str(r["matches"]), f"{r['play_min']:.1f}",
            f"{r['goals']} ({', '.join(map(str, r['per_match']))})", f"{r['goals_per_5min']:.1f}",
            f"{r['box_pct']:.0f}", f"{r['engaged_pct']:.0f}", f"{r['episodes']} -> {r['kicks']}",
            str(r["cleared"]), str(r["lost"]), str(r["goals_while_engaged"]),
            _num(r["ttk_med"], "{:.1f} s"), _num(r["kick_dur_med"], "{:.1f} s")]


def markdown_table(results: list[dict]) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(table_row(r)) + " |" for r in results]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="folder with <TAG>_<n>.trace.jsonl")
    ap.add_argument("tags", nargs="+", metavar="TAG")
    ap.add_argument("--keeper", default="robot_01")
    ap.add_argument("--opponent", default="robot_05")
    ap.add_argument("--json", help="write the per-setup list here (read by grid_compare.py --stats)")
    args = ap.parse_args()
    results = []
    for tag in args.tags:
        r = collect(Path(args.folder), tag, args.keeper, args.opponent)
        if r is None:
            print(f"warning: no usable traces for {tag}", file=sys.stderr)
        else:
            results.append(r)
    if not results:
        raise SystemExit("no traces found")
    print(markdown_table(results))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
