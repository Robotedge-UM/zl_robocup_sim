#!/usr/bin/env python3
"""Grid video of several setups of the same scenario file (host side; needs ffmpeg with drawtext, stdlib + PyYAML).

  python3 tools/strategy/grid_compare.py CLIPS_DIR -o OUT.mp4 --setup nokick="A. No RL kick" --setup kick="B. RL kick" \
      [--scenarios FILE.yaml] [--title LINE ...] [--stats STATS.json] [--font TTF]

CLIPS_DIR holds the clips `<TAG>__<scenario>__<n>.mp4` + sidecars `.json` written by
`scenario.py FILE.yaml all --record DIR --label TAG`, one TAG per setup. 2 to 4 `--setup TAG=LABEL`, in panel order
(1x2, 1x3 or 2x2). For every (scenario, run n) present in all setups: the clips side by side, the shorter ones frozen on
their last frame, a label per panel (`LABEL: what the keeper did`, from the sidecar's decisions), a timer (bottom right)
and `<scenario title>  (run n)` at the bottom. Without --scenarios the scenarios are found from the file names
(sorted, title = name); with it, the file gives the order and each scenario's `desc` is the title. Runs missing in a
setup are skipped with a warning. `--title` lines (repeatable) make a title card first; `--stats` (keeper_stats.py
--json) adds a stats card at the end. Output: H.264, yuv420p, 30 fps.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PANEL_W, PANEL_H = 960, 540
FPS = 30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MIN_SETUPS, MAX_SETUPS = 2, 4
TITLE_SECS, STATS_SECS = 6, 12
BOX = "fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=8"


# ---- parsing / labels (pure, unit tested) -------------------------------------------------------------------------
def parse_setup(text: str) -> tuple[str, str]:
    """'TAG=LABEL' -> (tag, label)."""
    tag, sep, label = text.partition("=")
    if not sep or not tag.strip() or not label.strip():
        raise ValueError(f"--setup {text!r}: expected TAG=LABEL")
    return tag.strip(), label.strip()


def parse_setups(texts: list[str]) -> list[tuple[str, str]]:
    setups = [parse_setup(t) for t in texts]
    if not MIN_SETUPS <= len(setups) <= MAX_SETUPS:
        raise ValueError(f"need {MIN_SETUPS} to {MAX_SETUPS} --setup, got {len(setups)}")
    tags = [t for t, _ in setups]
    if len(set(tags)) != len(tags):
        raise ValueError("--setup tags must be different")
    return setups


def mono_font(font: str) -> str:
    """The monospace twin of a DejaVu Sans font path (DejaVuSans-Bold.ttf -> DejaVuSansMono-Bold.ttf)."""
    p = Path(font)
    return str(p.with_name(p.name.replace("DejaVuSans", "DejaVuSansMono", 1)))


def keeper_action(info: dict) -> str:
    """What the keeper did in a clip, from the sidecar's decision counts."""
    dec = info.get("decisions", {})
    if dec.get("auto_visual_kick"):
        return "kicked"
    if not any(dec.get(k) for k in ("clear_chase", "clear_adjust")):
        return "never left the arc"
    return "went for it, no kick"


def panel_label(label: str, info: dict) -> str:
    return f"{label}: {keeper_action(info)}"


def discover_runs(names: list[str], tags: list[str]) -> list[tuple[str, int]]:
    """Sorted (scenario, n) found in clip file names `<TAG>__<scenario>__<n>.mp4` of any of the tags."""
    runs = set()
    for name in names:
        if not name.endswith(".mp4"):
            continue
        parts = name[:-4].split("__")
        if len(parts) == 3 and parts[0] in tags and parts[2].isdigit():
            runs.add((parts[1], int(parts[2])))
    return sorted(runs)


def order_runs(runs: list[tuple[str, int]], scenario_order: list[str] | None) -> list[tuple[str, int]]:
    """With a scenario order: follow it (runs of scenarios not listed are dropped); else keep the sorted order."""
    if not scenario_order:
        return sorted(runs)
    rank = {s: i for i, s in enumerate(scenario_order)}
    return sorted((r for r in runs if r[0] in rank), key=lambda r: (rank[r[0]], r[1]))


def clip_path(folder: Path, tag: str, scenario: str, n: int) -> Path:
    return Path(folder) / f"{tag}__{scenario}__{n}.mp4"


def run_title(titles: dict[str, str], scenario: str, n: int) -> str:
    return f"{titles.get(scenario, scenario)}  (run {n})"


def grid_layout(count: int) -> tuple[int, int]:
    """(columns, rows) of the panels: 2 -> 1x2, 3 -> 1x3, 4 -> 2x2."""
    return (2, 2) if count == 4 else (count, 1)


def xstack_layout(count: int) -> str:
    cols, _ = grid_layout(count)
    cells = []
    for i in range(count):
        c, r = i % cols, i // cols
        x = "+".join(f"w{j}" for j in range(c)) or "0"
        y = "+".join(f"h{j * cols}" for j in range(r)) or "0"
        cells.append(f"{x}_{y}")
    return "|".join(cells)


def stats_rows(stats: list[dict]) -> list[str]:
    """Monospace lines of the stats card."""
    rows = ["Match results (1v1 keeper vs striker, 14 x 9 m pitch)", "",
            f"{'setup':<10}{'play':>8}{'goals':>7}{'/5 min':>8}{'ball in box':>13}{'off arc':>9}"
            f"{'tries->kicks':>14}{'time to kick':>14}"]
    for r in stats:
        ttk = "-" if r["ttk_med"] != r["ttk_med"] else f"{r['ttk_med']:.1f} s"
        tk = "-" if not r["episodes"] else f"{r['episodes']}->{r['kicks']}"
        rows.append(f"{r['setup']:<10}{r['play_min']:>6.0f} m{r['goals']:>7}{r['goals_per_5min']:>8.1f}"
                    f"{r['box_pct']:>12.0f}%{r['engaged_pct']:>8.0f}%{tk:>14}{ttk:>14}")
    rows += ["", "Small samples: a first look, not proof"]
    return rows


def scenario_titles(path: Path) -> tuple[list[str], dict[str, str]]:
    """(scenario order, {name: desc}) of a scenario file, read with scenario.py's loader."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import scenario
    scenarios = scenario.load_scenarios(path)["scenarios"]
    return list(scenarios), {name: sc.get("desc") or name for name, sc in scenarios.items()}


# ---- ffmpeg -------------------------------------------------------------------------------------------------------
def esc(p) -> str:
    return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def encode_args() -> list[str]:
    return ["-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-an"]


def render_card(lines: list[str], secs: int, out: Path, tmp: str, size: tuple[int, int], font: str,
                fontsize: int = 44, centred: bool = True) -> None:
    """Text card: one drawtext per line (expansion off), centred or left-aligned (monospace tables)."""
    step = fontsize + 20
    y0 = f"(h-{step * len(lines)})/2"
    x = "(w-text_w)/2" if centred else "80"
    draws = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        t = Path(tmp) / f"{out.stem}_{i}.txt"
        t.write_text(line)
        draws.append(f"drawtext=fontfile='{esc(font)}':textfile='{esc(t)}':expansion=none:fontcolor=white:"
                     f"fontsize={fontsize}:x={x}:y={y0}+{i * step}")
    ffmpeg(["-f", "lavfi", "-i", f"color=c=0x101820:s={size[0]}x{size[1]}:d={secs}:r={FPS}",
            "-vf", ",".join(draws), *encode_args(), str(out)])


def build_filter(count: int, panel_files: list[str], title_file: str, pads: list[float], font: str) -> str:
    f = esc(font)
    parts = []
    for i in range(count):
        chain = f"[{i}:v]fps={FPS},scale={PANEL_W}:{PANEL_H},setsar=1"
        if pads[i] > 0.01:
            chain += f",tpad=stop_mode=clone:stop_duration={pads[i]:.3f}"
        chain += (f",drawtext=fontfile='{f}':textfile='{esc(panel_files[i])}':x=12:y=12:fontsize=26:{BOX}[v{i}]")
        parts.append(chain)
    timer = r"%{eif\:trunc(t)\:d}.%{eif\:mod(trunc(t*10)\,10)\:d} s"
    parts.append("".join(f"[v{i}]" for i in range(count)) + f"xstack=inputs={count}:layout={xstack_layout(count)}[g]")
    parts.append(f"[g]drawtext=fontfile='{f}':textfile='{esc(title_file)}':x=(w-text_w)/2:y=h-text_h-18:"
                 f"fontsize=34:{BOX},drawtext=fontfile='{f}':text='{timer}':x=w-text_w-16:y=h-text_h-18:"
                 f"fontsize=30:{BOX}[out]")
    return ";".join(parts)


def render_grid(clips: list[Path], labels: list[str], title: str, out: Path, tmp: str, font: str) -> None:
    longest = max(duration(p) for p in clips)
    panel_files = []
    for i, label in enumerate(labels):
        t = Path(tmp) / f"label{i}.txt"
        t.write_text(label)
        panel_files.append(str(t))
    tt = Path(tmp) / "title.txt"
    tt.write_text(title)
    script = Path(tmp) / "filter.txt"
    script.write_text(build_filter(len(clips), panel_files, str(tt), [longest - duration(p) for p in clips], font))
    ins = [a for p in clips for a in ("-i", str(p))]
    ffmpeg([*ins, "-filter_complex_script", str(script), "-map", "[out]", *encode_args(), str(out)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips_dir")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--setup", action="append", default=[], metavar="TAG=LABEL",
                    help="a setup (2 to 4, in panel order); clips are CLIPS_DIR/<TAG>__<scenario>__<n>.mp4")
    ap.add_argument("--scenarios", help="scenario file: order and titles (desc) of the scenarios")
    ap.add_argument("--title", action="append", default=[], help="title card line (repeatable; no card if none)")
    ap.add_argument("--stats", help="keeper_stats.py --json output: adds a stats card at the end")
    ap.add_argument("--font", default=FONT)
    args = ap.parse_args()
    try:
        setups = parse_setups(args.setup)
    except ValueError as e:
        ap.error(str(e))
    folder, out = Path(args.clips_dir), Path(args.out)
    tags = [t for t, _ in setups]
    order, titles = scenario_titles(Path(args.scenarios)) if args.scenarios else (None, {})
    runs = order_runs(discover_runs([p.name for p in folder.glob("*.mp4")], tags), order)
    cols, rows = grid_layout(len(setups))
    size = (cols * PANEL_W, rows * PANEL_H)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        segs = []
        if args.title:
            seg = Path(tmp) / "title.mp4"
            render_card(args.title, TITLE_SECS, seg, tmp, size, args.font, fontsize=40)
            segs.append(seg)
        for scen, n in runs:
            clips = [clip_path(folder, t, scen, n) for t in tags]
            absent = [c.name for c in clips if not (c.exists() and c.with_suffix(".json").exists())]
            if absent:
                print(f"warning: {scen} run {n}: missing {', '.join(absent)}, skipped", file=sys.stderr)
                continue
            labels = [panel_label(lab, json.loads(c.with_suffix(".json").read_text()))
                      for (_, lab), c in zip(setups, clips)]
            seg = Path(tmp) / f"{scen}_{n}.mp4"
            print(f"{scen} run {n}: " + " | ".join(labels))
            render_grid(clips, labels, run_title(titles, scen, n), seg, tmp, args.font)
            segs.append(seg)
        if not any(s.name != "title.mp4" for s in segs):
            raise SystemExit("no (scenario, n) found in all setups")
        if args.stats:
            seg = Path(tmp) / "stats.mp4"
            render_card(stats_rows(json.loads(Path(args.stats).read_text())), STATS_SECS, seg, tmp, size,
                        mono_font(args.font), fontsize=34, centred=False)
            segs.append(seg)
        lst = Path(tmp) / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in segs))
        ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
    print(f"wrote {out} ({duration(out):.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
