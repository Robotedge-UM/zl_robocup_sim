#!/usr/bin/env python3
"""Pass -> trap -> shot drill (the z01-pitchlab integrated eval) in robocup_sim: two Z01s of team B, no opponents, graded and recorded.

  ZL_RUNTIME=<release copy with z01_trap + z01_pass + z01_shot, tools/install_policy.sh> docker/sim.sh start
  docker/sim.sh exec 'cd zl_robocup_sim && ./robocup_sim up --role sim --robots robot_04,robot_05 --field large --headless --ball-source fov'
  docker/sim.sh exec 'cd zl_robocup_sim && ./robocup_sim up --role control --robots robot_04,robot_05 --field large'
  docker/sim.sh sim standup
  python3 tools/strategy/pass_drill.py --trials 10 --out results/pass_drill/<date>

No brain: like trap_drill.py the tool drives the robots through the runtime's own interfaces. The geometry is the integrated eval's
(scripts/ball_skills/integrated_eval.py, 22 x 14 m pitch, team B attacks the +x goal at x = 11):
  * R1 (robot_04, the passer) stands on its penalty-area line (x = -5.78, y ~ U(+-5)) facing +x; the ball 1-3 m ahead of it, +-1 m
    sideways (it runs up to it). R1 runs z01_pass (mode pass); its target is R2's position, given through the relay's
    /sim/target_override/robot_04 (perception/target_destination of R1 = R2 instead of the goal).
  * R2 (robot_05, the receiver) stands on the half line (x = 0, y ~ U(+-5)) facing R1 on the walk policy. It switches to z01_trap once
    R1 has kicked and the ball is heading for it (as the integrated eval starts the trap). Its target is the opponent goal
    (perception/target_destination).
  * Hand-off: once R2 has the ball settled (the trap success test of trap_drill.py, or touched and the ball slower than 0.15 m/s
    for 0.5 s) R2 switches to z01_shot: the same pass policy in shot mode, target = the goal (a harder kick). Then SHOT_S s.
Grading from ground truth: pass_reached (ball within 1.0 m of R2), trapped (trap success), handoff, goal (the ball crosses x = 11 with
|y| < 1.3), fell (either robot). Output (--out): trials.jsonl, summary.md, t<n>.mp4 per trial, z01_pass_trap_shot_robocup_sim.mp4
(title card, trials, results card), work/ (state logs, raw renders). --drive is the container side (ROS).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import before_after as ba  # noqa: E402
import highlights as hl  # noqa: E402
import side_by_side as sbs  # noqa: E402
import trap_drill as td  # noqa: E402

HOME, RECOVERY = td.HOME, td.RECOVERY
GOAL_X, GOAL_HALF = 11.0, 1.3
td.GOAL = (GOAL_X, 0.0)
R1_X, R2_X, Y_MAX = -5.7805, 0.0, 5.0
KICK_BALL_X, KICK_BALL_Y = (1.0, 3.0), 1.0
PASS_S = 8.0        # s for R1 to kick
RECV_S = 12.0       # s for R2 to get the ball settled after the kick
SHOT_S = 6.0
REACH_D = 1.0
AFTER_S = 1.5
TRIAL_CAP_S = 60.0
LABEL = ["z01_pass (P16) + z01_trap v1.1"]
BALL_NOTE = ["camera-FOV ball"]
TITLE = ["Pass -> trap -> shot in Zoomlion robocup_sim"]


def plan_trial(n: int, seed: int) -> dict:
    rng = random.Random(f"{seed}/pass/{n}")
    y1, y2 = rng.uniform(-Y_MAX, Y_MAX), rng.uniform(-Y_MAX, Y_MAX)
    bx, by = R1_X + rng.uniform(*KICK_BALL_X), y1 + rng.uniform(-KICK_BALL_Y, KICK_BALL_Y)
    th2 = math.atan2(y1 - y2, R1_X - R2_X)
    pass_d = math.hypot(R2_X - bx, y2 - by)
    turn = math.degrees(abs(td.wrap(math.atan2(-y2, GOAL_X - R2_X) - th2)))
    return {"n": n, "r1": [R1_X, round(y1, 3), 0.0], "r2": [R2_X, round(y2, 3), round(th2, 3)], "ball": [round(bx, 3), round(by, 3)],
            "pass_dist": round(pass_d, 2), "turn_deg": round(turn), "shot_dist": round(math.hypot(GOAL_X - R2_X, y2), 1)}


class Ball:
    def __init__(self):
        self.pts: list[tuple[float, float, float]] = []

    def add(self, t, x, y):
        self.pts.append((t, x, y))

    @property
    def xy(self):
        return self.pts[-1][1:] if self.pts else None

    def vel(self) -> tuple[float, float]:
        b = self.pts
        if len(b) < 2:
            return 0.0, 0.0
        t1, x1, y1 = b[-1]
        j = len(b) - 1
        while j > 0 and t1 - b[j][0] < 0.1:
            j -= 1
        t0, x0, y0 = b[j]
        dt = max(1e-3, t1 - t0)
        return (x1 - x0) / dt, (y1 - y0) / dt


def revive(rig, wait_s: float = 10.0) -> None:
    """A robot still down (the runtime's fall recovery has not got it up within ``wait_s``): the standup tool's
    ready -> reload -> walk sequence (``robocup_sim standup``), which policy_showcase.Rig.ensure_standing only runs when the
    robot has left RL_ACTIVE; a robot stuck in z01_amp_recovery on the ground stays RL_ACTIVE."""
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        rig.spin(0.2)
        if (rig.st["alt"] or 0.0) >= td.FALL_ALT:
            return
    sys.path.insert(0, str(ROOT / "tools"))
    import standup
    print(f"[pass] {rig.robot} is down (alt {rig.st['alt']}): standup", flush=True)
    sn = standup.Standup([rig.robot], 0.5, 40.0)
    while sn.tick():
        rig.rclpy.spin_once(sn, timeout_sec=0.2)
        time.sleep(0.1)
    sn.destroy_node()


def drive_trial(r1, r2, plan: dict, models: dict, work: Path) -> dict:
    from geometry_msgs.msg import Point
    name = f"t{plan['n']:02d}"
    state_dir = work / f"{name}.state"
    ball = Ball()
    pub_tgt = r1.node.create_publisher(Point, f"/sim/target_override/{r1.robot}", 10)
    spin = lambda s: (r1.spin(s / 2), r2.spin(s / 2))  # noqa: E731
    ev: dict = {}
    tl = []
    try:
        print(f"[pass] {name}: placing {plan}", flush=True)
        for rig in (r1, r2):
            revive(rig)
            rig.ensure_standing(HOME)
        r2.place(plan["r2"], tuple(plan["ball"]))
        r1.place(plan["r1"], tuple(plan["ball"]))
        spin(0.8)
        for rig in (r1, r2):
            rig.ensure_standing(HOME, 30.0)
        r2.place(plan["r2"], tuple(plan["ball"]))
        r1.place(plan["r1"], tuple(plan["ball"]))
        r1.statelog("stop")
        r1.statelog("start", str(state_dir))
        end = time.monotonic() + 6.0
        while time.monotonic() < end and not ((state_dir / "state.bin").exists() and (state_dir / "state.bin").stat().st_size > 12):
            spin(0.2)
        tgt = Point(x=plan["r2"][0], y=plan["r2"][1], z=0.0)
        for _ in range(5):
            pub_tgt.publish(tgt)
            spin(0.05)
        ev["wall_start"] = time.time()
        ok, msg = r1.switch_model(models["pass"])
        if not ok:
            raise RuntimeError(f"R1 switch to {models['pass']} failed: {msg}")
        t0 = time.monotonic()
        phase, t_phase = "pass", t0
        b0 = tuple(plan["ball"])
        settled_since = None
        w = td.Watch()
        goal = fell = False
        next_row, stop_at = t0, None
        while True:
            now = time.monotonic()
            if stop_at is not None and now >= stop_at:
                break
            if now - t0 > TRIAL_CAP_S:   # never hang on a stalled sim / lost topic
                ev.setdefault("end", "stalled")
                break
            spin(0.02)
            if r1.st["ball"] is not None:   # the rig's persistent /sim/ball_pose subscription
                ball.add(time.monotonic(), *r1.st["ball"])
            if phase in ("pass", "wait"):
                pub_tgt.publish(tgt)
            b, p1, p2 = ball.xy, r1.st["pose"], r2.st["pose"]
            if not (b and p1 and p2):
                continue
            vx, vy = ball.vel()
            sp = math.hypot(vx, vy)
            d2 = math.hypot(b[0] - p2[0], b[1] - p2[1])
            for k, rig in (("r1", r1), ("r2", r2)):
                if ((rig.st["alt"] or 1.0) < td.FALL_ALT or rig.st["model"] == RECOVERY) and f"{k}_fell" not in ev:
                    ev[f"{k}_fell"] = round(now - t0, 2)
            if d2 < REACH_D and "reached" not in ev:
                ev["reached"] = round(now - t0, 2)
            if phase == "pass":
                if math.hypot(b[0] - b0[0], b[1] - b0[1]) > 0.3 and sp > 0.5 and "kick" not in ev:
                    ev["kick"] = round(now - t0, 2)
                toward = ((p2[0] - b[0]) * vx + (p2[1] - b[1]) * vy) / max(1e-6, d2) > 0.2
                if "kick" in ev and (toward or d2 < 2.0):
                    ev["wall_trap"] = time.time()
                    ok, msg = r2.switch_model(models["trap"])
                    if not ok:
                        raise RuntimeError(f"R2 switch to {models['trap']} failed: {msg}")
                    ev["trap_start"] = round(time.monotonic() - t0, 2)
                    phase, t_phase = "trap", time.monotonic()
                elif now - t0 > PASS_S + (3.0 if "kick" in ev else 0.0):
                    ev["end"] = "no_pass"
                    stop_at = now
            elif phase == "trap":
                if now - t_phase > 2.0 and r1.st["model"] != HOME and "r1_home" not in ev:
                    r1.switch_model(HOME)
                    ev["r1_home"] = True
                w.update(now, p2, b, r2.st["alt"], r2.st["model"])
                slow = w.touched_t is not None and sp < 0.15
                settled_since = (settled_since or now) if slow else None
                if w.success_t is not None or (settled_since is not None and now - settled_since >= 0.5):
                    ev["trapped"] = w.success_t is not None
                    ev["handoff"] = round(now - t0, 2)
                    ev["wall_shot"] = time.time()
                    ok, msg = r2.switch_model(models["shot"])
                    if not ok:
                        raise RuntimeError(f"R2 switch to {models['shot']} failed: {msg}")
                    phase, t_phase = "shot", time.monotonic()
                elif now - t_phase > RECV_S or "r2_fell" in ev:
                    ev["end"] = "r2_fell" if "r2_fell" in ev else "no_trap"
                    stop_at = now + AFTER_S
            elif phase == "shot" and stop_at is None:
                if b[0] > GOAL_X:
                    goal = abs(b[1]) < GOAL_HALF
                    ev["end"] = "goal" if goal else "wide"
                    ev["goal_t"] = round(now - t0, 2)
                    stop_at = now + AFTER_S
                elif abs(b[1]) > 7.0 or b[0] < -11.0:
                    ev["end"] = "out"
                    stop_at = now + AFTER_S
                elif now - t_phase > SHOT_S or "r2_fell" in ev:
                    ev["end"] = "r2_fell" if "r2_fell" in ev else "mis_hit"  # no shot reached the goal line in SHOT_S: the strike missed or only nudged the ball (overstep), not a power problem
                    stop_at = now + AFTER_S
            if now >= next_row:
                tl.append({"t": round(now - t0, 2), "phase": phase, "ball": [round(b[0], 2), round(b[1], 2)], "speed": round(sp, 2),
                           "r1": r1.st["model"], "r2": r2.st["model"], "p2": [round(v, 2) for v in p2]})
                next_row += 0.1
        ev["wall_end"] = time.time()
        spin(0.3)
        r1.statelog("stop")
        fell = "r1_fell" in ev or "r2_fell" in ev
        res = {**plan, "name": name, **ev, "goal": goal, "fell": fell, "verdict": ev.get("end", "error"),
               "trap_final": {k: round(v, 3) if isinstance(v, float) else v for k, v in w.last.items()},
               "state_dir": f"{name}.state", "timeline": tl}
        print(f"[pass] {name}: {res['verdict'].upper()} kick {ev.get('kick')} reached {ev.get('reached')} trapped {ev.get('trapped')} "
              f"handoff {ev.get('handoff')} fell {fell}", flush=True)
        return res
    finally:
        r1.node.destroy_publisher(pub_tgt)
        for rig in (r1, r2):
            try:
                rig.switch_model(HOME)
            except Exception:
                pass


def drive(args, out: Path) -> int:
    import rclpy
    import policy_showcase as ps
    rclpy.init()
    r1, r2 = ps.Rig(args.passer), ps.Rig(args.receiver)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    jl = out / "trials.jsonl"
    done = {json.loads(ln)["name"] for ln in jl.read_text().splitlines() if ln.strip()} if jl.exists() else set()
    models = {"pass": args.pass_model, "trap": args.trap_model, "shot": args.shot_model}
    try:
        for rig in (r1, r2):
            rig.wait_for(lambda rig=rig: rig.st["state"] and rig.st["model"] and rig.st["alt"] is not None and rig.st["pose"] is not None
                         and rig.st["ball"] is not None, 30.0, f"no state for {rig.robot}: is the sim up with control?")
        for n in range(1, args.trials + 1):
            plan = plan_trial(n, args.seed)
            name = f"t{n:02d}"
            if name in done:
                continue
            try:
                res = drive_trial(r1, r2, plan, models, work)
            except Exception as e:  # noqa: BLE001 - one broken trial must not end the run
                print(f"[pass] {name}: ERROR {e}", flush=True)
                r1.statelog("stop")
                res = {**plan, "name": name, "verdict": "error", "error": str(e)}
            with jl.open("a") as f:
                f.write(json.dumps(res) + "\n")
    finally:
        r1.statelog("stop")
        for rig in (r1, r2):
            rig.node.destroy_node()
        rclpy.shutdown()
    return 0


# ---- rendering (host) -------------------------------------------------------------------------------------------------
VERDICT_TEXT = {"goal": "GOAL", "wide": "SHOT WIDE", "out": "BALL OUT", "mis_hit": "MIS-HIT", "shot_short": "MIS-HIT", "no_trap": "NOT CONTROLLED",
                "no_pass": "NO PASS", "r2_fell": "RECEIVER FELL", "stalled": "STALLED", "error": "ERROR"}


def load_trials(out: Path) -> list[dict]:
    rows = {}
    for ln in (out / "trials.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[r["name"]] = r
    return sorted(rows.values(), key=lambda r: r["n"])


def render_trial(r: dict, out: Path, workspaces: Path, tmp: Path) -> Path | None:
    work = out / "work"
    state = work / r["state_dir"] if r.get("state_dir") else None
    if not state or not (state / "state.bin").exists() or "wall_start" not in r:
        return None
    sl = hl.StateLog(state)
    t0 = max(sl.first + 0.2, sl.sim_of_wall(r["wall_start"]) - 0.3)
    t1 = min(sl.last - 0.2, sl.sim_of_wall(r["wall_end"]))
    if t1 - t0 < 1.0:
        return None
    x1, y1, _ = r["r1"]
    x2, y2, _ = r["r2"]
    # side-on wide shots (MuJoCo azimuth = the viewing direction: 90 = looking +y, from the -y touchline)
    ts = sl.sim_of_wall(r["wall_shot"]) if r.get("wall_shot") else t1
    ts = min(max(ts, t0 + 0.5), t1)
    shots = [{"t0": round(t0, 3), "t1": round(ts, 3), "speed": 1.0,
              "camera": {"type": "free", "lookat": [(x1 + x2) / 2 + 0.5, (y1 + y2) / 2, 0.0],
                         "distance": max(9.0, 0.8 * math.hypot(x2 - x1, y2 - y1) + 5.0), "azimuth": 90.0, "elevation": -38.0}}]
    if t1 - ts > 0.3:
        shots.append({"t0": round(ts, 3), "t1": round(t1, 3), "speed": 1.0,
                      "camera": {"type": "free", "lookat": [(x2 + GOAL_X) / 2, y2 / 2, 0.0],
                                 "distance": max(9.0, 0.8 * math.hypot(GOAL_X - x2, y2) + 5.0), "azimuth": 90.0, "elevation": -38.0}})
    sf = work / f"{r['name']}.shots.json"
    sf.write_text(json.dumps(shots))
    raw = work / f"{r['name']}.raw.mp4"
    if not raw.exists():
        hl.sim_replay(hl.container_state_dir(work / r["name"], workspaces), sf, raw, workspaces)
    dur = sum(hl.replay_frames(s["t0"], s["t1"], 1.0) for s in shots) / hl.FPS
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    k = r["name"]
    txt = lambda nm, s: hl.textfile(tmp, f"{k}.{nm}", s)  # noqa: E731
    clip_t = lambda wall: sl.sim_of_wall(wall) - t0  # noqa: E731
    title = f"Trial {r['n']}: pass {r['pass_dist']:.1f} m -> trap (turn {r['turn_deg']} deg) -> shot {r['shot_dist']:.1f} m"
    parts = [f"drawtext={f}textfile='{txt('t', title)}':x=14:y=14:fontsize=30:{hl.BOX}:expansion=none",
             f"drawtext={f}textfile='{txt('m', LABEL[0] + ' | zl_robot 1.2.28 robocup_sim | ' + BALL_NOTE[0] + ' | no opponents')}'"
             f":x=14:y=h-text_h-14:fontsize=22:{hl.BOX}:expansion=none"]
    marks = [("wall_start", "R1: pass policy (target = R2)"), ("wall_trap", "R2: trap policy (target = goal)"),
             ("wall_shot", "R2: shot (pass policy, shot mode)")]
    for i, (key, s) in enumerate(marks):
        if r.get(key):
            ta = clip_t(r[key])
            parts.append(f"drawtext={f}textfile='{txt(f'p{i}', s)}':x=14:y=62:fontsize=26:{hl.BOX}:expansion=none:"
                         f"enable='gte(t,{ta:.2f})*lt(t,{ta + 2.5:.2f})'")
    v = r["verdict"]
    colour = "0x7CFC9A" if v == "goal" else "0xff7a6b"
    t_res = max(0.0, dur - AFTER_S - 0.2)
    parts.append(f"drawtext={f}textfile='{txt('v', VERDICT_TEXT.get(v, v))}':x=(w-text_w)/2:y=h*0.2:fontsize=64:fontcolor={colour}:"
                 f"box=1:boxcolor=black@0.6:boxborderw=12:expansion=none:enable='gte(t,{t_res:.2f})'")
    clip = out / f"{r['name']}.mp4"
    hl.ffmpeg("-i", str(raw), "-vf", "tpad=stop_mode=clone:stop_duration=1.0," + ",".join(parts), *hl.ENC, str(clip))
    return clip


def count(rows, cond) -> str:
    n = len(rows)
    k = sum(1 for r in rows if cond(r))
    return f"{k}/{n} ({100 * k / n:.0f} %)" if n else "-"


def summary_lines(trials: list[dict]) -> list[str]:
    return [f"pass reached R2 (within {REACH_D} m): {count(trials, lambda r: r.get('reached') is not None)}",
            f"trapped (ball settled in front, facing goal): {count(trials, lambda r: r.get('trapped'))}",
            f"hand-off to the shot: {count(trials, lambda r: r.get('handoff') is not None)}",
            f"goals: {count(trials, lambda r: r.get('goal'))}",
            f"a robot fell: {count(trials, lambda r: r.get('fell'))}"]


def render(trials: list[dict], out: Path, workspaces: Path) -> Path:
    parts = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        work = out / "work"
        png = tmp / "title.png"
        hl.card_png([(TITLE[0], 44, "white"),
                     ("zl_robot 1.2.28 runtime (robot_rl_manager adapters), MuJoCo, 22 x 14 m pitch, no opponents", 26, "0xbfd3e6"),
                     ("", 20, "white"),
                     ("R1 (penalty line) passes to R2 (half line) with the pass policy: target = R2", 26, "white"),
                     ("R2 receives with the trap policy and turns to the opponent goal", 26, "white"),
                     ("then shoots with the same pass policy in shot mode (stronger kick, target = goal)", 26, "white"),
                     ("", 20, "white"),
                     (f"Ball: {BALL_NOTE[0]}. Geometry as the z01-pitchlab integrated eval.", 24, "0xffe28a")], png, tmp)
        parts.append(work / "title.mp4")
        hl.card_clip(png, 6.0, parts[-1])
        for r in trials:
            c = render_trial(r, out, workspaces, tmp)
            if c:
                parts.append(c)
        png = tmp / "summary.png"
        lines = [("Results", 44, "white"), ("", 16, "white")] + [(s, 26, "white") for s in summary_lines(trials)] + [("", 16, "white")]
        lines += [(f"{r['name']}: {r['verdict']:<11} pass {r['pass_dist']:>4.1f} m, turn {r['turn_deg']:>3} deg, shot {r['shot_dist']:>4.1f} m", 18,
                   "0xbfd3e6") for r in trials]
        hl.card_png(lines, png, tmp, mono=True)
        parts.append(work / "summary.mp4")
        hl.card_clip(png, 8.0, parts[-1])
        comp = out / "z01_pass_trap_shot_robocup_sim.mp4"
        hl.concat(parts, comp)
    return comp


def summary_md(trials: list[dict]) -> str:
    out = ["# Pass -> trap -> shot in robocup_sim", ""] + [f"- {s}" for s in summary_lines(trials)] + [
        "", "| trial | verdict | pass m | turn deg | shot m | kick s | reached s | trap start s | trapped | hand-off s | fell |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in trials:
        out.append(f"| {r['name']} | {r['verdict']} | {r['pass_dist']} | {r['turn_deg']} | {r['shot_dist']} | {r.get('kick')} | {r.get('reached')} "
                   f"| {r.get('trap_start')} | {r.get('trapped')} | {r.get('handoff')} | {r.get('fell')} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "pass_drill" / time.strftime("%Y%m%d")))
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passer", default="robot_04")
    ap.add_argument("--receiver", default="robot_05")
    ap.add_argument("--pass-model", default="z01_pass")
    ap.add_argument("--trap-model", default="z01_trap")
    ap.add_argument("--shot-model", default="z01_shot")
    ap.add_argument("--ball-note", default=BALL_NOTE[0])
    ap.add_argument("--label", default=LABEL[0])
    ap.add_argument("--plan", action="store_true", help="print the trial plans and exit")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--drive", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    BALL_NOTE[0], LABEL[0] = args.ball_note, args.label
    if args.plan:
        for n in range(1, args.trials + 1):
            print(json.dumps(plan_trial(n, args.seed)))
        return 0
    if args.drive:
        if not td.ros_env_ok():
            if os.environ.get("TRAP_DRILL_REEXEC"):
                raise SystemExit("ROS environment missing even after re-exec")
            import scenario
            cmd = scenario.run_env(10) + "exec python3 " + " ".join(shlex.quote(a) for a in [str(Path(__file__).resolve())] + argv)
            os.execvpe("bash", ["bash", "-c", cmd], {**os.environ, "TRAP_DRILL_REEXEC": "1"})
        return drive(args, out)
    workspaces = ba.workspaces_root()
    cout = ba.container_path(out, workspaces)
    out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        cmd = (f"cd {ba.CTR_ROOT} && python3 tools/strategy/pass_drill.py --drive --out {shlex.quote(cout)} --trials {args.trials} "
               f"--seed {args.seed} --passer {args.passer} --receiver {args.receiver} --pass-model {args.pass_model} "
               f"--trap-model {args.trap_model} --shot-model {args.shot_model}")
        subprocess.run([str(ba.SIM), "exec", cmd], check=False)
    trials = load_trials(out)
    (out / "summary.md").write_text(summary_md(trials))
    print((out / "summary.md").read_text())
    if not args.no_render:
        print(f"[pass] {render(trials, out, workspaces)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
