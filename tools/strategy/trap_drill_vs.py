#!/usr/bin/env python3
"""Side-by-side compilation of two trap_drill.py runs with the same seed (same ball plans, same pushes).

  python3 tools/strategy/trap_drill_vs.py --left results/trap_drill/<run A> --left-label "z01_trap v1.2" \
      --right results/trap_drill/<run B> --right-label "TR28 137999" --title "..." --out <dir>

Each run must already have its per-trial clips (<drill><n>.mp4, trap_drill.py without --no-render). Per trial the two
captioned clips are scaled to half width, the shorter one is held on its last frame, and a label bar names each
column. Then: title card, the trials, a results card with both runs' rates per drill.
Output: <out>/trap_drill_vs.mp4 (segments in <out>/vs_work/).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import highlights as hl  # noqa: E402
import side_by_side as sbs  # noqa: E402
import trap_drill as td  # noqa: E402

HW, HH, TOP = 960, 540, 64


def duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def pair(a: Path, b: Path, la: str, lb: str, dst: Path, tmp: Path, key: str) -> None:
    da, db = duration(a), duration(b)
    longest = max(da, db)
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    flt = []
    for i, d in enumerate((da, db)):
        chain = f"[{i}:v]fps={hl.FPS},scale={HW}:{HH},setsar=1"
        if longest - d > 0.001:
            chain += f",tpad=stop_mode=clone:stop_duration={longest - d:.3f}"
        flt.append(chain + f"[v{i}]")
    lab = [hl.textfile(tmp, f"{key}.l{i}", s) for i, s in enumerate((la, lb))]
    flt.append(f"[v0][v1]hstack=inputs=2,pad={2 * HW}:{HH + TOP}:0:{TOP}:color=0x0e1621,"
               f"drawtext={f}textfile='{lab[0]}':x=({HW}-text_w)/2:y=14:fontsize=34:fontcolor=0xbfd3e6:expansion=none,"
               f"drawtext={f}textfile='{lab[1]}':x={HW}+({HW}-text_w)/2:y=14:fontsize=34:fontcolor=0xffe28a:expansion=none")
    hl.ffmpeg("-i", str(a), "-i", str(b), "-filter_complex", ";".join(flt), *hl.ENC, str(dst))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--left-label", required=True)
    ap.add_argument("--right-label", required=True)
    ap.add_argument("--title", default="Trap drills with pushes: side by side")
    ap.add_argument("--subtitle", action="append", default=[], help="extra title-card line (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    left, right, out = Path(a.left).resolve(), Path(a.right).resolve(), Path(a.out).resolve()
    tl, tr = {r["name"]: r for r in td.load_trials(left)}, {r["name"]: r for r in td.load_trials(right)}
    names = sorted(set(tl) & set(tr), key=lambda k: (tl[k]["drill"], tl[k]["n"]))
    work = out / "vs_work"
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        png = tmp / "title.png"
        lines = [(a.title, 44, "white"), ("", 18, "white"),
                 (f"left: {a.left_label}    right: {a.right_label}", 30, "0xffe28a"),
                 ("same seeded ball plans and pushes on both sides", 26, "0xbfd3e6"), ("", 18, "white")]
        lines += [(s, 26, "white") for s in a.subtitle]
        hl.card_png(lines, png, tmp)
        parts.append(work / "title.mp4")
        hl.card_clip(png, 6.0, parts[-1])
        for d in sorted({tl[k]["drill"] for k in names}):
            ks = [k for k in names if tl[k]["drill"] == d]
            png = tmp / f"intro_{d}.png"
            hl.card_png([(td.DRILL_TEXT[d], 40, "white"), ("", 18, "white"),
                         (f"{a.left_label}: {td.rate([tl[k] for k in ks])} trapped", 30, "0xbfd3e6"),
                         (f"{a.right_label}: {td.rate([tr[k] for k in ks])} trapped", 30, "0xffe28a")], png, tmp)
            parts.append(work / f"intro_{d}.mp4")
            hl.card_clip(png, 3.0, parts[-1])
            for k in ks:
                ca, cb = left / f"{k}.mp4", right / f"{k}.mp4"
                if not (ca.exists() and cb.exists()):
                    print(f"[vs] {k}: clip missing, skipped", flush=True)
                    continue
                dst = work / f"vs_{k}.mp4"
                pair(ca, cb, a.left_label, a.right_label, dst, tmp, k)
                parts.append(dst)
        png = tmp / "summary.png"
        lines = [("Results", 44, "white"), ("", 14, "white")]
        for lab, rows, col in ((a.left_label, tl, "0xbfd3e6"), (a.right_label, tr, "0xffe28a")):
            lines.append((lab, 30, col))
            lines += [(s, 24, "white") for s in td.summary_lines([rows[k] for k in names])]
            lines.append(("", 14, "white"))
        lines += [(f"{k}: {tl[k]['verdict']:<10} | {tr[k]['verdict']:<10}"
                   + (f"  push {tl[k]['push']['f']:.0f} N {tl[k]['push']['when']}" if tl[k].get("push") else ""),
                   18, "0xbfd3e6") for k in names]
        hl.card_png(lines, png, tmp, mono=True)
        parts.append(work / "summary.mp4")
        hl.card_clip(png, 10.0, parts[-1])
        comp = out / "trap_drill_vs.mp4"
        hl.concat(parts, comp)
    (out / "vs_summary.json").write_text(json.dumps(
        {"left": a.left_label, "right": a.right_label,
         "trials": {k: [tl[k]["verdict"], tr[k]["verdict"]] for k in names}}, indent=1))
    print(f"[vs] {comp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
