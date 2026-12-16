#!/usr/bin/env python3
"""Keeper drill, trap OFF vs ON: the same seeded shots at a brain-driven keeper, with the z01_trap policy off, then on.

One Z01 (robot_01, team A goal_keeper) runs the brain under test in PLAY. keeper_drill.py's geometry and seeding fire
N ground shots at team A's goal (shot n is the same for the same --seed); the sim's own ball topics move the ball
(/sim/set_ball_pose, /sim/set_ball_twist). Per trial:
  1. the keeper is put on its goal line (team A frame (-6.5, 0), facing the field), the ball parked at the centre,
     the referee in PLAYING (the opponent has the kick-off, so the keeper's "kicking off" gate stays shut);
  2. the ball is placed at the shot's origin (2.5-4.5 m out from the goal line, 2.6-3.6 m wide), rests --settle s;
  3. the shot is fired at its target on the goal line (speed --speed, default 2.5-5 m/s);
  4. watched until goal / the ball wide / at rest / --watch s, and --after s once the trap policy has ended.
All N shots run with strategy.gk_trap_enable=false (normal keeper), then the same N with it true, set at runtime with
`ros2 param set /brain_node strategy.gk_trap_enable` (GoalieDecide reads it every tick) and read back.

Per trial (trials.jsonl): outcome goal / saved-deflected / trapped-controlled / missed-wide (plus trap-uncontrolled:
the trap ran but the ball was not under control), whether rl_manager ran z01_trap and when (s after the shot), ball
speed and position relative to the keeper at the end of the trap (or the end of the watch), the keeper's decisions, the
brain's `keeper/*` telemetry lines, and localization: the brain's own pose (/soccer/robot_pose/<robot>) against the sim's
ground truth, before / during / after the trap. NOTE: in this sim the brain's pose comes from the ground-truth relay
(no vision markers), so the error shows pose-pipeline latency and jumps, not a real self-localization error.

Output (--out, default results/keeper_trap_drill/<YYYYMMDD_HHMM>): trials.jsonl, summary.md, <cond><nn>.state (per-trial
state logs, model.mjb hard-linked between them), keeper_trap_drill.mp4 (title card, one segment per shot with trap OFF
on the left and ON on the right, results card) and work/ (raw replays).

--geometry halfline: shots from the halfway line (x = 0, team A frame) instead. --origins N (default 7) origins, 0.3 m inside
the touch lines, ordered left to right as the shooter sees them (facing the goal: its left is -y), each shooting the
shooter's left corner, then the right (|y| = 1.07 m, posts at 1.3), 2N shots, one fixed --speed (default 5 m/s: measured
5.0 -> ~3.2 m/s on arrival after ~7.7 m; 4 -> 2.4, 6 -> 4.1). Output default ..._halfline; camera raised behind the goal.
  python3 tools/strategy/keeper_trap_drill.py --geometry halfline --origins 7 --seed 7

Rerun everything with one command (needs the container on the trap runtime and the brain workspace built there):

  export ZL_CONTAINER=zl-trap-sim ZL_RUNTIME=$HOME/.cache/zl_robot/1.2.28-robotedge
  docker/sim.sh build-brain <brain ws> --cmake-args -DENABLE_RERUN=OFF           # once per brain change
  python3 tools/strategy/keeper_trap_drill.py --shots 8 --seed 7 --out results/keeper_trap_drill/<tag>

That brings the sim up (docker/sim.sh up --robots robot_01 --ball-source fov --headless --brain-ws-a <brain ws>
--no-layout), drives both conditions, brings it down, then renders (never two heavy jobs at once). --no-bringup drives
a sim you started yourself and leaves it up; --render-only redoes summary and video from an earlier run.
--drive and --helper are the container-side modes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import before_after as ba  # noqa: E402
import highlights as hl  # noqa: E402
import scenario as scn  # noqa: E402
import side_by_side as sbs  # noqa: E402

GOAL_X, POST_Y = -7.0, 1.3            # team A's frame: its goal line at x = -7, posts at +-1.3
KEEPER_HOME = (-6.5, 0.0, 0.0)        # team A frame (x, y, theta)
HOME = "z01_pa_walk"
TRAP = "z01_trap"
RECOVERY = "z01_amp_recovery"
PARAM = "strategy.gk_trap_enable"
RANGE_PARAM = "strategy.gk_trap_max_range_m"
TRAP_EXTRA_S = 12.0     # a trap still running when the watch ends may run this much longer (hand-back is captured)
FALL_ALT = 0.55
BALL_Z = 0.11
TRAP_LABEL = os.environ.get("KTD_TRAP_LABEL", "z01_trap v1.2")  # name of the installed trap policy, shown in the video / summary
CONDS = ("off", "on")
COND_TEXT = {"off": "trap OFF (normal keeper)", "on": f"trap ON ({TRAP_LABEL})"}
OUTCOME_TEXT = {"goal": "GOAL", "saved-deflected": "SAVED (deflected)", "trapped-controlled": "TRAPPED (controlled)",
                "missed-wide": "MISSED (wide / short)", "deflected-out": "DEFLECTED OUT (wide of the posts)", "trap-uncontrolled": "TRAP RAN, NOT CONTROLLED",
                "error": "ERROR"}
GOOD = ("saved-deflected", "trapped-controlled", "deflected-out")
GOAL_CENTRE = (GOAL_X, 0.0)
COOLDOWN_S = 2.0                      # strategy.gk_trap_cooldown_s default
CONTROLLED_SPEED, CONTROLLED_DIST = 0.8, 1.5
LOC_FRESH_S = 0.3                     # a brain pose older than this is not compared
POST_TRAP_LOC_S = 5.0
PRE_S, END_PAD_S, MAX_CLIP_S = 1.0, 0.8, 9.5


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---- grading and localization (pure, unit tested) ---------------------------------------------------------------------
def keeper_rel(bx: float, by: float, kx: float, ky: float, kth: float) -> dict:
    """Ball relative to the keeper: along = ahead of it, lat = to its left, both m."""
    dx, dy = bx - kx, by - ky
    return {"dist": math.hypot(dx, dy), "along": dx * math.cos(kth) + dy * math.sin(kth),
            "lat": -dx * math.sin(kth) + dy * math.cos(kth)}


def grade(samples: list[dict]) -> dict:
    """Outcome of one shot from its samples (t s after the shot; bx, by, bspeed, bvx, bvy in team A's frame; kx, ky, kth
    the keeper's ground-truth pose; model = rl_manager's active model). Pure."""
    if not samples:
        return {"outcome": "error", "detail": "no samples"}
    t_goal = t_wide = t_defl = t_on = t_off = None
    kmin = math.inf
    prev = None
    for s in samples:
        if s["bx"] < GOAL_X:
            if abs(s["by"]) < POST_Y:
                t_goal = s["t"] if t_goal is None else t_goal
            else:
                t_wide = s["t"] if t_wide is None else t_wide
        if s["model"] == TRAP and t_on is None:
            t_on = s["t"]
        if t_on is not None and t_off is None and s["model"] != TRAP:
            t_off = s["t"]
        d = math.hypot(s["bx"] - s["kx"], s["by"] - s["ky"])
        kmin = min(kmin, d)
        if prev is not None and s["t"] - prev["t"] >= 0.1 and t_defl is None:
            v0, v1 = prev["bspeed"], s["bspeed"]
            turn = (abs(math.atan2(prev["bvx"] * s["bvy"] - prev["bvy"] * s["bvx"],
                                   prev["bvx"] * s["bvx"] + prev["bvy"] * s["bvy"])) if v0 > 0.2 and v1 > 0.2 else 0.0)
            if d < 0.6 and (turn > math.radians(25) or (v0 > 0.5 and v1 < 0.67 * v0)):
                t_defl = s["t"]
        if prev is None or s["t"] - prev["t"] >= 0.1:
            prev = s
    ref = samples[-1]
    if t_on is not None:     # the ball at the end of the trap, else at the end of the watch
        ref = next((s for s in samples if t_off is not None and s["t"] >= t_off), samples[-1])
    rel = keeper_rel(ref["bx"], ref["by"], ref["kx"], ref["ky"], ref["kth"])
    controlled = t_on is not None and ref["bspeed"] < CONTROLLED_SPEED and rel["dist"] < CONTROLLED_DIST
    last = samples[-1]
    touched = t_defl is not None or (t_on is not None and kmin < 0.6)
    if t_goal is not None:
        outcome, detail = "goal", f"crossed the line at {t_goal:.2f} s"
    elif controlled:
        outcome, detail = "trapped-controlled", "ball slow and close at the end of the trap"
    elif t_wide is not None and touched:
        outcome, detail = "deflected-out", f"keeper touched it, it crossed the line outside the posts at {t_wide:.2f} s"
    elif t_on is not None:
        outcome, detail = "trap-uncontrolled", "trap ran, ball not stopped within reach"
    elif t_defl is not None:
        outcome, detail = "saved-deflected", f"keeper touched it at {t_defl:.2f} s"
    elif t_wide is not None:
        outcome, detail = "missed-wide", "crossed the goal line outside the posts"
    else:
        outcome, detail = "missed-wide", "stopped short / never reached the line"
    kd = [math.hypot(s["kx"] - GOAL_CENTRE[0], s["ky"] - GOAL_CENTRE[1]) for s in samples]
    at5 = next((d for s, d in zip(samples, kd) if s["t"] >= 5.0), None)
    return {"outcome": outcome, "detail": detail, "t_goal": t_goal, "t_wide": t_wide, "t_deflect": t_defl,
            "keeper_goal_dist_max": round(max(kd), 2), "keeper_goal_dist_end": round(kd[-1], 2),
            "keeper_goal_dist_t5": None if at5 is None else round(at5, 2), "t_trap_on": t_on,
            "t_trap_off": t_off, "trap_ran": t_on is not None, "keeper_min_dist": round(kmin, 2),
            "ref": {"t": round(ref["t"], 2), "speed": round(ref["bspeed"], 2), **{k: round(v, 2) for k, v in rel.items()}},
            "final_ball": [round(last["bx"], 2), round(last["by"], 2)], "final_speed": round(last["bspeed"], 2),
            "final_rel": {k: round(v, 2) for k, v in keeper_rel(last["bx"], last["by"], last["kx"], last["ky"], last["kth"]).items()},
            "post_trap_max_speed": round(max((s["bspeed"] for s in samples if t_off is not None and s["t"] >= t_off),
                                             default=0.0), 2)}


def loc_errors(samples: list[dict], t_on: float | None, t_off: float | None) -> dict:
    """Brain pose vs ground truth per phase: pre (before the trap; the whole shot when it never ran), during, post
    (POST_TRAP_LOC_S after it). Each {n, mean/p95/max pos error m, max heading error rad}. Samples carry bx..kth and
    bp = (x, y, th) with bp_age s, or bp None."""
    phases: dict[str, list[tuple[float, float]]] = {"pre": [], "during": [], "post": []}
    for s in samples:
        if not s.get("bp") or s["bp_age"] > LOC_FRESH_S:
            continue
        pe = math.hypot(s["bp"][0] - s["kx"], s["bp"][1] - s["ky"])
        he = abs(wrap(s["bp"][2] - s["kth"]))
        if t_on is None or s["t"] < t_on:
            ph = "pre"
        elif t_off is None or s["t"] <= t_off:
            ph = "during"
        elif s["t"] <= t_off + POST_TRAP_LOC_S:
            ph = "post"
        else:
            continue
        phases[ph].append((pe, he))
    out = {}
    for ph, v in phases.items():
        if not v:
            out[ph] = None
            continue
        pos = sorted(p for p, _ in v)
        out[ph] = {"n": len(v), "mean_m": round(statistics.fmean(pos), 4), "p95_m": round(pos[int(0.95 * (len(pos) - 1))], 4),
                   "max_m": round(pos[-1], 4), "max_heading_rad": round(max(h for _, h in v), 4)}
    # the biggest single-step jump of the brain's pose that the ground truth did not make
    jump = 0.0
    prev = None
    for s in samples:
        if not s.get("bp") or s["bp_age"] > LOC_FRESH_S:
            prev = None
            continue
        if prev is not None:
            db = math.hypot(s["bp"][0] - prev["bp"][0], s["bp"][1] - prev["bp"][1])
            dg = math.hypot(s["kx"] - prev["kx"], s["ky"] - prev["ky"])
            jump = max(jump, db - dg)
        prev = s
    out["max_unexplained_step_m"] = round(max(jump, 0.0), 4)
    return out


# ---- container side: the brain's domain-100 topics ----------------------------------------------------------------------
def helper_main(robot: str) -> None:
    """Print the brain's decision, pose, ground truth and keeper/* telemetry as JSON lines (domain 100, brain ws sourced)."""
    import rclpy
    from geometry_msgs.msg import Pose2D
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node("keeper_trap_drill_helper")
    be = QoSProfile(depth=256, reliability=ReliabilityPolicy.BEST_EFFORT)

    def emit(d: dict) -> None:
        d["w"] = time.time()
        print(json.dumps(d), flush=True)

    def on_strategy(m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        emit({"k": "dec", "dec": str(d.get("dec", "")), "gc": str(d.get("gc", "")), "ctl": d.get("ctl")})

    node.create_subscription(String, f"/soccer/brain_strategy/{robot}", on_strategy, be)
    node.create_subscription(Pose2D, f"/soccer/robot_pose/{robot}",
                             lambda m: emit({"k": "bp", "x": m.x, "y": m.y, "th": m.theta}), be)
    node.create_subscription(Pose2D, f"/soccer/ground_truth_pose/{robot}",
                             lambda m: emit({"k": "gt100", "x": m.x, "y": m.y, "th": m.theta}), be)
    try:
        from brain.msg import LocalizationTelemetry, TelemetryEvent

        def on_ev(m):
            if m.path.startswith("keeper/") or m.path.startswith("GoalieDecide"):
                emit({"k": "ev", "path": m.path, "text": m.text})

        node.create_subscription(TelemetryEvent, "/soccer/telemetry/events", on_ev, be)
        node.create_subscription(LocalizationTelemetry, "/soccer/telemetry/localization",
                                 lambda m: emit({"k": "loc", "success": bool(m.success), "code": int(m.result_code),
                                                 "residual": float(m.residual)}), be)
    except ImportError as e:
        print(json.dumps({"error": f"brain messages not found: {e}"}), flush=True)
    print(json.dumps({"ready": True}), flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


class Brain:
    """Reader of the helper's lines: latest decision / pose, the decision log, keeper/* events, fix telemetry."""

    def __init__(self, brain_ws: str, robot: str):
        self.brain_ws, self.robot = brain_ws, robot
        pre = f"source {brain_ws}/install/setup.bash; "
        cmd = scn.run_env(100) + pre + f"exec python3 {shlex.quote(str(Path(__file__).resolve()))} --helper --robot {robot}"
        self.proc = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     start_new_session=True)
        self.dec = self.gc = ""
        self.ctl = None
        self.bp: tuple[float, float, float, float] | None = None   # wall, x, y, th
        self.decs: list[tuple[float, str]] = []
        self.events: list[tuple[float, str, str]] = []
        self.fixes: list[tuple[float, bool]] = []
        self.ready = threading.Event()
        self.error = ""
        threading.Thread(target=self._read, daemon=True).start()
        if not self.ready.wait(30.0):
            raise RuntimeError(f"the domain-100 helper did not start ({self.error or 'no output'})")

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            k = d.get("k")
            if d.get("ready"):
                self.ready.set()
            elif "error" in d:
                self.error = d["error"]
            elif k == "dec":
                self.ctl, self.gc = d["ctl"], d["gc"]
                if d["dec"] != self.dec:
                    self.decs.append((d["w"], d["dec"]))
                self.dec = d["dec"]
            elif k == "bp":
                self.bp = (d["w"], d["x"], d["y"], d["th"])
            elif k == "ev":
                self.events.append((d["w"], d["path"], d["text"]))
            elif k == "loc":
                self.fixes.append((d["w"], d["success"]))

    def since(self, wall: float, wall_end: float = 1e18) -> dict:
        decs = [(w, d) for w, d in self.decs if wall <= w <= wall_end]
        seq = []
        for _, d in decs:
            if not seq or seq[-1] != d:
                seq.append(d)
        return {"decisions": seq, "events": [(round(w - wall, 2), p, t) for w, p, t in self.events if wall <= w <= wall_end],
                "fixes": sum(1 for w, ok in self.fixes if wall <= w <= wall_end and ok),
                "fix_tries": sum(1 for w, _ in self.fixes if wall <= w <= wall_end)}

    def set_param(self, value: bool, name: str = PARAM) -> str:
        """ros2 param set <name> (a bool), read back; returns the value the brain reports."""
        return self.set_named(name, "true" if value else "false")

    def set_named(self, name: str, text: str) -> str:
        pre = scn.run_env(100) + f"source {self.brain_ws}/install/setup.bash; "
        subprocess.run(["bash", "-c", pre + f"ros2 param set /brain_node {name} {text}"], capture_output=True, text=True,
                       timeout=30)
        return self.get_named(name)

    def get_named(self, name: str) -> str:
        pre = scn.run_env(100) + f"source {self.brain_ws}/install/setup.bash; "
        r = subprocess.run(["bash", "-c", pre + f"ros2 param get /brain_node {name}"], capture_output=True, text=True,
                           timeout=30)
        return r.stdout.strip()

    def close(self) -> None:
        try:
            os.killpg(self.proc.pid, 15)
        except (ProcessLookupError, PermissionError):
            pass


LOG_RE = re.compile(r"\[INFO\] \[(\d+\.\d+)\] \[brain_node\]: \[(keeper/[a-z_]+)\] (.*)")


def brain_log_events(robot: str, wall0: float, wall1: float) -> list[tuple[float, str, str]]:
    """The brain's own keeper/* log lines between two unix times, from the run's brain log (complete, unlike the
    5 Hz-per-path telemetry stream)."""
    try:
        run = json.loads((ROOT / "runtime/active.json").read_text())["run_id"]
        text = (ROOT / "runtime" / run / "logs" / f"brain_{robot}.log").read_text(errors="replace")
    except (OSError, ValueError, KeyError):
        return []
    out = []
    for ln in text.splitlines()[-4000:]:
        m = LOG_RE.search(ln)
        if m and wall0 <= float(m.group(1)) <= wall1:
            out.append((round(float(m.group(1)) - wall0, 2), m.group(2), m.group(3)))
    return out


def release_reason(tl: dict, g: dict) -> str | None:
    """How the trap session ended: the brain's early-release line (intercepted / left arc), else the policy ended by
    itself, else it was still running when the watch ended (timeout). None when the trap never ran."""
    if not g.get("trap_ran"):
        return None
    return tl.get("release") or ("policy ended" if g.get("t_trap_off") is not None else "timeout")


def trap_loc(events: list) -> dict:
    """What the brain's keeper/trap_loc lines say: marker fixes while the policy ran, the pose jump after hand-back."""
    out: dict = {}
    for _, path, text in events:
        m = re.search(r"start trap rc=\d+ ball range=([\d.]+)", text)
        if path == "keeper/trap" and m and "start_range_m" not in out:
            out["start_range_m"] = float(m.group(1))
        if path == "keeper/trap" and text.startswith("release: intercepted") and "release" not in out:
            out["release"] = "intercepted"
        if path == "keeper/trap" and text.startswith("release: left arc") and "release" not in out:
            out["release"] = "left arc"
        if path != "keeper/trap_loc":
            continue
        m = re.search(r"fixes_in_trap=(\d+)", text)
        if m and text.startswith("trap end"):
            out["fixes_in_trap"] = int(m.group(1))
        m = re.search(r"jump=([\d.]+) m dtheta=([\d.]+) rad .*?([\d.]+) m from pose at trap end", text)
        if m:
            out["handback_jump_m"], out["handback_dtheta_rad"] = float(m.group(1)), float(m.group(2))
        if "no marker fix" in text:
            out["no_fix_after_handback"] = True
    return out


# ---- container side: driving ---------------------------------------------------------------------------------------------
def to_world(x: float, y: float) -> tuple[float, float]:
    return -x, -y


HALF_MARGIN = 0.3        # m inside the touch lines (at +-4.5) for the outermost half-line origins
CORNER_Y = 1.07          # m: aim just inside the post (posts at +-1.3)


def halfline_origins(k: int) -> list[float]:
    """k origins on the halfway line, y in team A's frame, ordered left to right as the SHOOTER sees them (facing the
    goal, i.e. toward -x, whose left is -y), 0.3 m inside the touch lines."""
    edge = 4.5 - HALF_MARGIN
    return [round(-edge + 2 * edge * i / max(1, k - 1), 3) for i in range(k)] if k > 1 else [0.0]


def halfline_plan(n: int, origins: int, speed: float) -> dict:
    """Shot n (1-based): origin (n-1)//2 left to right, the shooter's left corner first, then the right one."""
    oy = halfline_origins(origins)[(n - 1) // 2]
    left = n % 2 == 1                       # shooter's left = -y in team A's frame
    return {"n": n, "geometry": "halfline", "side": "left" if oy < 0 else "right" if oy > 0 else "centre",
            "corner": "left" if left else "right", "x": 0.0, "y": oy, "target_y": -CORNER_Y if left else CORNER_Y,
            "speed": speed}


def shot_plan(seed: int, n: int, speed_spec: str, geometry: str = "keeper", origins: int = 7) -> dict:
    if geometry == "halfline":
        return halfline_plan(n, origins, float(speed_spec))
    import keeper_drill as kd
    first = __import__("random").Random(seed).choice((1, -1))
    pick = kd.speed_picker(speed_spec, seed)
    return {"n": n, "geometry": "keeper", **kd.plan_shot(kd.shot_rng(seed, n), first * (-1) ** (n - 1), pick(n))}


class Drill:
    def __init__(self, rig, brain: Brain, a):
        self.rig, self.brain, self.a = rig, brain, a
        self.range_cfg: float | None = None     # strategy.gk_trap_max_range_m as the brain reports it
        self.enable_cfg: bool | None = None     # strategy.gk_trap_enable as the brain reports it
        from geometry_msgs.msg import Point, Pose2D, Vector3
        self.P = (Point, Pose2D, Vector3)
        self.pub_keeper = rig.pub_pose
        self.last_trap_end = 0.0

    def place(self, ball: tuple[float, float] | None = None, keeper: bool = True) -> None:
        """One round of teleports: the keeper home (world frame), the ball at rest at `ball` (team A frame)."""
        Point, Pose2D, Vector3 = self.P
        if keeper:
            hx, hy = to_world(KEEPER_HOME[0], KEEPER_HOME[1])
            self.pub_keeper.publish(Pose2D(x=hx, y=hy, theta=math.pi))
        if ball is not None:
            bx, by = to_world(*ball)
            self.rig.pub_ball.publish(Point(x=bx, y=by, z=BALL_Z))
            self.rig.pub_twist.publish(Vector3(x=0.0, y=0.0, z=0.0))

    def referee_playing(self, timeout: float = 15.0) -> None:
        tid = scn.kick_off_team_id(self.a.robot, "opponent")
        if tid is None:
            raise RuntimeError("cannot determine the GameController team id (referee :8090 / manager :8092?)")
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            scn.http_post(scn.REFEREE_URL + "/api/command", {"cmd": "patch", "patch": {
                "state": scn.GC_PLAYING, "secondary_state": 0, "kick_off_team": tid}})
            self.rig.spin(0.4)
            if self.brain.gc.startswith("PLAY"):
                return
        raise RuntimeError(f"brain gc is {self.brain.gc!r}, never PLAY")

    def reset(self) -> None:
        """Keeper standing on the walk policy at its goal line, ball parked at the centre, brain in PLAY, trap idle."""
        rig = self.rig
        rig.ensure_standing(HOME, 40.0)
        end = time.monotonic() + 40.0
        stable = 0
        while time.monotonic() < end:
            self.place((0.0, 0.0))
            rig.spin(0.2)
            self.referee_playing()
            p = rig.st["pose"]
            near = bool(p) and math.hypot(p[0] - KEEPER_HOME[0], p[1] - KEEPER_HOME[1]) < 0.3 \
                and abs(wrap(p[2] - KEEPER_HOME[2])) < 0.5
            quiet = rig.st["model"] == HOME and self.brain.dec != "trap" and time.time() - self.last_trap_end > COOLDOWN_S + 1.5
            stable = stable + 1 if near and quiet else 0
            if stable >= 8:
                return
        raise RuntimeError(f"keeper not home / quiet: pose {rig.st['pose']} model {rig.st['model']} dec {self.brain.dec}")

    def trial(self, cond: str, plan: dict, out: Path, total: int) -> dict:
        from geometry_msgs.msg import Point, Vector3
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        rig, brain, a = self.rig, self.brain, self.a
        name = f"{cond}{plan['n']:02d}"
        state_dir = out / f"{name}.state"
        balls: list[tuple[float, float, float]] = []   # (monotonic, x, y) team A frame
        sub = rig.node.create_subscription(
            Point, "/sim/ball_pose", lambda m: balls.append((time.monotonic(), -m.x, -m.y)),
            QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        try:
            print(f"[ktd] {name}: reset, shot {plan}", flush=True)
            self.reset()
            rig.statelog("stop")
            for attempt in (1, 2):
                rig.statelog("start", str(state_dir))
                end = time.monotonic() + 6.0
                while time.monotonic() < end and not ((state_dir / "state.bin").exists()
                                                        and (state_dir / "state.bin").stat().st_size > 12):
                    rig.spin(0.2)
                if (state_dir / "state.bin").exists() and (state_dir / "state.bin").stat().st_size > 12:
                    break
                if attempt == 2:
                    raise RuntimeError(f"the sim did not start the state log in {state_dir}")
            wall_log = time.time()
            rig.spin(0.3)
            self.place((plan["x"], plan["y"]), keeper=False)
            t_set = time.monotonic()
            while time.monotonic() - t_set < a.settle:
                self.place((plan["x"], plan["y"]), keeper=False)
                rig.spin(0.1)
            if not balls:
                raise RuntimeError("no /sim/ball_pose")
            bx, by = balls[-1][1:]
            d = math.atan2(plan["target_y"] - by, GOAL_X - bx)
            vx, vy = plan["speed"] * math.cos(d), plan["speed"] * math.sin(d)
            wall_shot = time.time()
            t_shot = time.monotonic()
            samples: list[dict] = []
            next_row = t_shot
            trap_end_at = None
            trap_seen = False
            rest_since = None
            stop_at = None
            while True:
                now = time.monotonic()
                if now - t_shot < 0.25:
                    rig.pub_twist.publish(Vector3(x=-vx, y=-vy, z=0.0))   # world frame
                limit = a.watch + (TRAP_EXTRA_S if trap_seen and trap_end_at is None else 0.0)
                done = now - t_shot > limit or (stop_at is not None and now >= stop_at)
                # a trap still running: keep watching until it ends and the hand-back line is out (--trap-extra)
                if trap_seen and trap_end_at is None and now - t_shot <= a.watch + TRAP_EXTRA_S:
                    done = False
                if trap_end_at is not None and now - trap_end_at < 1.5:
                    done = False
                if done:
                    break
                rig.spin(0.02)
                s, now = rig.st, time.monotonic()
                if not (s["pose"] and balls):
                    continue
                if now >= next_row:
                    next_row = now + 0.05
                    # ball velocity over about 0.1 s
                    j = len(balls) - 1
                    while j > 0 and balls[-1][0] - balls[j][0] < 0.1:
                        j -= 1
                    t0b, x0, y0 = balls[j]
                    t1b, x1, y1 = balls[-1]
                    dt = max(1e-3, t1b - t0b)
                    bvx, bvy = (x1 - x0) / dt, (y1 - y0) / dt
                    bp = brain.bp
                    rec = {"t": round(now - t_shot, 3), "wall": time.time(), "bx": x1, "by": y1,
                           "bvx": bvx, "bvy": bvy, "bspeed": math.hypot(bvx, bvy),
                           "kx": s["pose"][0], "ky": s["pose"][1], "kth": s["pose"][2], "alt": s["alt"],
                           "model": s["model"], "dec": brain.dec,
                           "bp": [bp[1], bp[2], bp[3]] if bp else None,
                           "bp_age": round(time.time() - bp[0], 3) if bp else None}
                    samples.append(rec)
                    if stop_at is None:
                        fell = (s["alt"] is not None and s["alt"] < FALL_ALT) or s["model"] == RECOVERY
                        crossed = x1 < GOAL_X - 0.05
                        if crossed:
                            stop_at = now + 1.2
                        elif fell:
                            stop_at = now + 1.0
                        # the trap ended: watch a little longer (the keeper clears), then stop
                        trap_seen = trap_seen or rec["model"] == TRAP
                        if trap_seen and rec["model"] != TRAP and trap_end_at is None:
                            trap_end_at = now
                            self.last_trap_end = time.time()
                        if trap_end_at is not None and now - trap_end_at > a.after:
                            stop_at = now
                        # at rest for 1.2 s after being moved (and no trap running): nothing more will happen
                        if rec["bspeed"] < 0.1 and rec["t"] > 1.0 and rec["model"] != TRAP:
                            rest_since = rest_since or now
                            if now - rest_since > 1.2:
                                stop_at = now
                        else:
                            rest_since = None
            wall_end = time.time()
            rig.spin(0.3)
            rig.statelog("stop")
            if any(r["model"] == TRAP for r in samples):
                self.last_trap_end = time.time()
            g = grade(samples)
            loc = loc_errors(samples, g.get("t_trap_on"), g.get("t_trap_off"))
            info = brain.since(wall_log, wall_end)
            rig.spin(0.3)   # the hand-back line follows the trap end by ~10 ms
            events = brain_log_events(a.robot, wall_log, time.time()) or info["events"]
            res = {"name": name, "cond": cond, "n": plan["n"], "shots": total, **{k: plan[k] for k in
                   ("geometry", "side", "x", "y", "target_y", "speed")}, "corner": plan.get("corner"),
                   "direction_deg": round(math.degrees(d), 1), "from_keeper_m": round(math.hypot(bx - KEEPER_HOME[0], by - KEEPER_HOME[1]), 2),
                   **g, "loc": loc, "decisions": info["decisions"], "trap_range": self.range_cfg, "enable_cfg": self.enable_cfg, "on_note": a.on_note if cond == "on" else None, "events": events[:40],
                   "trap_loc": trap_loc(events), "release": release_reason(trap_loc(events), g),
                   "trap_duration_s": (None if g.get("t_trap_on") is None else round(
                       (g["t_trap_off"] if g.get("t_trap_off") is not None else samples[-1]["t"]) - g["t_trap_on"], 2)),
                   "fixes": info["fixes"], "fix_tries": info["fix_tries"], "fell": any(
                       (r["alt"] is not None and r["alt"] < FALL_ALT) or r["model"] == RECOVERY for r in samples),
                   "wall_log": wall_log, "wall_shot": wall_shot, "wall_end": wall_end, "state_dir": f"{name}.state",
                   "timeline": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in samples
                                if int(r["t"] * 20 + 0.5) % 2 == 0]}
            print(f"[ktd] {name}: {g['outcome'].upper()} trap_on {g.get('t_trap_on')} ref {g.get('ref')} "
                  f"dec {info['decisions']} loc {loc.get('pre')}", flush=True)
            return res
        finally:
            rig.node.destroy_subscription(sub)


def drive(a, out: Path) -> int:
    import rclpy
    import policy_showcase as ps
    rclpy.init()
    rig = ps.Rig(a.robot)
    brain = Brain(a.brain_ws, a.robot)
    jl = out / "trials.jsonl"
    done = set()
    if jl.exists():
        done = {json.loads(ln)["name"] for ln in jl.read_text().splitlines() if ln.strip()}
    prev_auto = (scn.http_get(scn.MANAGER_URL + "/api/snapshot").get("mode") or {}).get("auto")
    orig_range = None
    if prev_auto:
        scn.http_post(scn.MANAGER_URL + "/api/command", {"cmd": "set_auto", "on": False})
    try:
        rig.wait_for(lambda: rig.st["state"] and rig.st["model"] and rig.st["alt"] is not None
                     and rig.st["pose"] is not None and rig.st["ball"] is not None, 30.0,
                     "no state / rl_manager status / IMU / ground truth: is the sim up with control?")
        end = time.monotonic() + 20.0
        while brain.ctl is None and time.monotonic() < end:
            rig.spin(0.1)
        if brain.ctl is None:
            raise SystemExit(f"no /soccer/brain_strategy/{a.robot} on domain 100: is the brain up?")
        drill = Drill(rig, brain, a)
        for cond in CONDS:
            want = cond == "on"
            got = brain.set_param(want)
            print(f"[ktd] {PARAM}={want}: brain reports '{got}'", flush=True)
            if ("True" if want else "False") not in got:
                raise SystemExit(f"could not set {PARAM}={want} (brain says '{got}')")
            drill.enable_cfg = "True" in got
            if want and a.trap_range is not None:
                if orig_range is None:
                    orig_range = brain.get_named(RANGE_PARAM)
                got = brain.set_named(RANGE_PARAM, repr(float(a.trap_range)))
                print(f"[ktd] {RANGE_PARAM}={a.trap_range:g} (was '{orig_range}'): brain reports '{got}'", flush=True)
                if abs(float(got.split(":")[-1]) - a.trap_range) > 1e-6:
                    raise SystemExit(f"could not set {RANGE_PARAM}={a.trap_range} (brain says '{got}')")
            rng = brain.get_named(RANGE_PARAM)
            drill.range_cfg = float(rng.split(":")[-1])
            print(f"[ktd] {cond}: {PARAM}={drill.enable_cfg}, {RANGE_PARAM}={drill.range_cfg:g} (read back)", flush=True)
            for n in range(1, a.shots + 1):
                name = f"{cond}{n:02d}"
                if name in done:
                    continue
                plan = shot_plan(a.seed, n, a.speed, a.geometry, a.origins)
                try:
                    res = drill.trial(cond, plan, out, a.shots)
                except Exception as e:   # noqa: BLE001 - one broken trial must not end the run
                    print(f"[ktd] {name}: ERROR {e}", flush=True)
                    rig.statelog("stop")
                    res = {"name": name, "cond": cond, "n": n, "shots": a.shots, **plan, "outcome": "error", "error": str(e)}
                with jl.open("a") as f:
                    f.write(json.dumps(res) + "\n")
    finally:
        try:
            brain.set_param(False)
            if a.trap_range is not None:
                restore = "4.0"
                try:
                    if orig_range:
                        restore = orig_range.split(":")[-1].strip()
                except Exception:   # noqa: BLE001
                    pass
                print(f"[ktd] {RANGE_PARAM} restored: {brain.set_named(RANGE_PARAM, restore)}", flush=True)
        except Exception:   # noqa: BLE001
            pass
        if prev_auto:
            scn.http_post(scn.MANAGER_URL + "/api/command", {"cmd": "set_auto", "on": True})
        rig.statelog("stop")
        brain.close()
        rig.node.destroy_node()
        rclpy.shutdown()
    return 0


# ---- report and video (host) -----------------------------------------------------------------------------------------------
def load_trials(out: Path) -> list[dict]:
    rows = {}
    for ln in (out / "trials.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[r["name"]] = r
    return sorted(rows.values(), key=lambda r: (CONDS.index(r["cond"]), r["n"]))


def rate(rows: list[dict], kinds: tuple[str, ...] | str) -> str:
    kinds = (kinds,) if isinstance(kinds, str) else kinds
    n = len(rows)
    k = sum(r["outcome"] in kinds for r in rows)
    return f"{k}/{n} ({100 * k / n:.0f} %)" if n else "-"


def loc_summary(rows: list[dict], phase: str) -> str:
    vals = [r["loc"][phase] for r in rows if r.get("loc") and r["loc"].get(phase)]
    if not vals:
        return "-"
    n = sum(v["n"] for v in vals)
    mean = sum(v["mean_m"] * v["n"] for v in vals) / n
    return (f"{mean * 100:.1f} cm mean, {max(v['p95_m'] for v in vals) * 100:.1f} cm worst p95, "
            f"{max(v['max_m'] for v in vals) * 100:.1f} cm max, {math.degrees(max(v['max_heading_rad'] for v in vals)):.1f} deg "
            f"max heading ({n} samples, {len(vals)} trials)")


def summary_lines(trials: list[dict]) -> list[str]:
    out = []
    for cond in CONDS:
        rows = [r for r in trials if r["cond"] == cond and r["outcome"] != "error"]
        kinds: dict[str, int] = {}
        for r in rows:
            kinds[r["outcome"]] = kinds.get(r["outcome"], 0) + 1
        out.append(f"{COND_TEXT[cond]}: goals against {rate(rows, 'goal')}, stopped (saved or trapped) "
                   f"{rate(rows, GOOD)}")
        out.append("   " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
    on = [r for r in trials if r["cond"] == "on" and r["outcome"] != "error"]
    lat = sorted(r["t_trap_on"] for r in on if r.get("t_trap_on") is not None)
    out.append(f"z01_trap ran in {sum(bool(r.get('trap_ran')) for r in on)}/{len(on)} shots"
               + (f", on {lat[len(lat) // 2]:.2f} s after the shot (median, {lat[0]:.2f} - {lat[-1]:.2f})" if lat else ""))
    return out


def kd_metrics(r: dict) -> tuple[float, float, float | None] | None:
    """Keeper's distance from the goal centre (m): max over the trial, at its end, at 5 s after the shot. Uses the
    recorded metrics, else the 10 Hz timeline of an older run; None when neither exists."""
    if r.get("keeper_goal_dist_max") is not None:
        return r["keeper_goal_dist_max"], r["keeper_goal_dist_end"], r.get("keeper_goal_dist_t5")
    tl = r.get("timeline") or []
    if not tl:
        return None
    kd = [math.hypot(x["kx"] - GOAL_CENTRE[0], x["ky"] - GOAL_CENTRE[1]) for x in tl]
    at5 = next((d for x, d in zip(tl, kd) if x["t"] >= 5.0), None)
    return round(max(kd), 2), round(kd[-1], 2), None if at5 is None else round(at5, 2)


def trap_duration(r: dict) -> float | None:
    if r.get("trap_duration_s") is not None:
        return r["trap_duration_s"]
    if r.get("t_trap_on") is not None and r.get("t_trap_off") is not None:
        return round(r["t_trap_off"] - r["t_trap_on"], 2)
    return None


def compare_lines(trials: list[dict], prev: list[dict] | None, a) -> list[str]:
    """Per-shot OFF / ON / previous-ON table and the totals: outcome, trap release, duration, keeper distance from goal."""
    cells = lambda m: "n/a" if m is None else f"{m[0]:.2f} / {m[1]:.2f}"
    byn: dict[int, dict[str, dict]] = {}
    for r in trials:
        byn.setdefault(r["n"], {})[r["cond"]] = r
    pv = {r["n"]: r for r in (prev or []) if r["cond"] == "on"}
    pl = getattr(a, "compare_label", "previous ON")
    head = ["| # | origin / corner | OFF | OFF keeper from goal (max / end m) | ON | release | trap on (s) / range (m) | duration (s) | "
            "ON keeper from goal (max / end m) |"]
    sep = ["|---|---|---|---|---|---|---|---|---|"]
    if prev:
        head[0] += f" {pl} | {pl} duration (s) | {pl} keeper from goal (max / end m) |"
        sep[0] += "---|---|---|"
    out = ["", "## Comparison per shot: OFF / ON / " + (pl if prev else "-"), ""] + head + sep
    for n in sorted(byn):
        off, on = byn[n].get("off", {}), byn[n].get("on", {})
        r0 = on or off
        org = f"y {r0.get('y'):+.1f}, {r0.get('corner')}" if r0.get("geometry") == "halfline" else str(r0.get("side"))
        tl = on.get("trap_loc") or {}
        row = (f"| {n} | {org} | {off.get('outcome', '-')} | {cells(kd_metrics(off)) if off else '-'} | {on.get('outcome', '-')} | "
               f"{on.get('release') or '-'} | {on.get('t_trap_on', '-') if on.get('t_trap_on') is not None else '-'} / "
               f"{tl.get('start_range_m', '-')} | {trap_duration(on) if trap_duration(on) is not None else '-'} | "
               f"{cells(kd_metrics(on)) if on else '-'} |")
        if prev:
            q = pv.get(n)
            if q:
                d = trap_duration(q)
                row += f" {q.get('outcome', '-')} | {d if d is not None else '-'} | {cells(kd_metrics(q))} |"
            else:
                row += " - | - | n/a |"
        out.append(row)
    out += ["", "### Totals", "", "| | goals against | trapped-controlled | deflected-out | saved-deflected | trap-uncontrolled | missed-wide | "
            "mean trap duration (s) | mean keeper from goal: max / end (m) |", "|---|---|---|---|---|---|---|---|---|"]
    groups = [("OFF", [r for r in trials if r["cond"] == "off"]), ("ON (this run)", [r for r in trials if r["cond"] == "on"])]
    if prev:
        groups.append((pl, [r for r in prev if r["cond"] == "on"]))
    for lab, rows in groups:
        rows = [r for r in rows if r.get("outcome") != "error"]
        cnt = lambda k: sum(r["outcome"] == k for r in rows)
        dur = [d for d in (trap_duration(r) for r in rows) if d is not None]
        km = [m for m in (kd_metrics(r) for r in rows) if m]
        d_txt = f"{statistics.fmean(dur):.2f}" if dur else "-"
        k_txt = f"{statistics.fmean(m[0] for m in km):.2f} / {statistics.fmean(m[1] for m in km):.2f}" if km else "n/a"
        out.append(f"| {lab} | {cnt('goal')}/{len(rows)} | {cnt('trapped-controlled')} | {cnt('deflected-out')} | "
                   f"{cnt('saved-deflected')} | {cnt('trap-uncontrolled')} | {cnt('missed-wide')} | {d_txt} | {k_txt} |")
    on = [r for r in trials if r["cond"] == "on" and r.get("trap_ran")]
    rel: dict[str, int] = {}
    for r in on:
        rel[r.get("release") or "?"] = rel.get(r.get("release") or "?", 0) + 1
    out += ["", f"Release reasons (this run, ON): " + (", ".join(f"{k} {v}" for k, v in sorted(rel.items())) or "-"), ""]
    return out


def summary_md(trials: list[dict], a, prev: list[dict] | None = None) -> str:
    byn: dict[int, dict[str, dict]] = {}
    for r in trials:
        byn.setdefault(r["n"], {})[r["cond"]] = r
    out = ["# Keeper drill: trap OFF vs ON", "",
           f"{a.shots} seeded shots (seed {a.seed}, speed {a.speed} m/s), one Z01 keeper ({a.robot}), brain "
           f"`{Path(a.brain_ws).name}`, `{PARAM}` false then true at runtime. Same shot n in both conditions.", ""]
    if a.trap_range is not None:
        out += [f"`{RANGE_PARAM}` set to {a.trap_range:g} m at runtime for the trap-ON block (restored afterwards), "
                f"read back from the brain.", ""]
    elif getattr(a, "range_read", None) is not None:
        out += [f"`{PARAM}` set explicitly (false for OFF, true for ON) and read back; `{RANGE_PARAM}` is the brain's own value, "
                f"read back: {a.range_read:g} m.", ""]
    out += [f"- {s.strip()}" if not s.startswith("   ") else f"  - {s.strip()}" for s in summary_lines(trials)]
    if trials and trials[0].get("geometry") == "halfline":
        out += ["", f"Half-line geometry: {a.origins} origins on the halfway line (x = 0), y from {halfline_origins(a.origins)[0]:+.1f} to "
                f"{halfline_origins(a.origins)[-1]:+.1f} m in team A's frame, ordered left to right as the shooter sees them "
                f"(facing the goal; the shooter's left is -y). Each origin shoots the left corner, then the right (y = "
                f"{CORNER_Y} m, posts at 1.3), at {a.speed} m/s. Corners are as the shooter sees the goal."]
    out += ["", "## Per shot", "",
            "| # | side / origin | speed | from keeper | target y | OFF outcome | OFF decisions | ON outcome | trap on (s) | ball range at trap start (m) | ON ball at end of trap "
            "(speed / dist / along / lat) | ON decisions |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted(byn):
        off, on = byn[n].get("off", {}), byn[n].get("on", {})
        r0 = on or off
        ref = on.get("ref") or {}
        refs = (f"{ref['speed']:.2f} m/s / {ref['dist']:.2f} / {ref['along']:+.2f} / {ref['lat']:+.2f} m" if ref else "-")
        origin = (f"y {r0.get('y'):+.1f}, {r0.get('corner')} corner" if r0.get("geometry") == "halfline" else r0.get("side"))
        out.append(f"| {n} | {origin} | {r0.get('speed')} | {r0.get('from_keeper_m')} m | {r0.get('target_y')} | "
                   f"{off.get('outcome', '-')} | {' > '.join(off.get('decisions', [])[:8])} | {on.get('outcome', '-')} | "
                   f"{on.get('t_trap_on') if on.get('t_trap_on') is not None else '-'} | "
                   f"{(on.get('trap_loc') or {}).get('start_range_m', '-')} | {refs} | "
                   f"{' > '.join(on.get('decisions', [])[:9])} |")
    out += compare_lines(trials, prev, a)
    out += ["", "## Localization (brain pose vs sim ground truth)", "",
            "In this sim the brain's pose is fed by the ground-truth relay (no vision markers), so these are pipeline "
            "latency / jump figures, not a real self-localization error. `ground truth` is the sim's pose for the keeper; "
            "`brain` is /soccer/robot_pose. 'pre' = before the trap (the whole shot when it never ran).", "",
            "| condition | phase | brain vs ground truth |", "|---|---|---|"]
    for cond in CONDS:
        rows = [r for r in trials if r["cond"] == cond and r["outcome"] != "error"]
        for ph in (("pre",) if cond == "off" else ("pre", "during", "post")):
            out.append(f"| {cond} | {ph} | {loc_summary(rows, ph)} |")
    jumps = {c: max([r["loc"]["max_unexplained_step_m"] for r in trials if r["cond"] == c and r.get("loc")] or [0.0])
             for c in CONDS}
    out += ["", f"Largest brain-pose step that the ground truth did not make: off {jumps['off'] * 100:.1f} cm, "
            f"on {jumps['on'] * 100:.1f} cm. ", ""]
    tl = [(r["name"], r["trap_loc"]) for r in trials if r["cond"] == "on" and r.get("trap_loc")]
    if tl:
        out += ["Marker fixes the brain counted while the trap policy ran, and its pose jump at hand-back "
                "(`keeper/trap_loc`):", "", "| trial | marker fixes during trap | pose jump at first fix after hand-back |", "|---|---|---|"]
        out += [f"| {nm} | {t.get('fixes_in_trap', '-')} | "
                + (f"{t['handback_jump_m'] * 100:.1f} cm, {math.degrees(t['handback_dtheta_rad']):.1f} deg"
                   if "handback_jump_m" in t else "no fix within 5 s" if t.get("no_fix_after_handback") else "-") + " |"
                for nm, t in tl]
        out += [""]
    ev = [(r["name"], e) for r in trials if r["cond"] == "on" for e in r.get("events", []) if e[1].startswith("keeper/trap")]
    if ev:
        out += ["## Brain `keeper/trap*` telemetry (trap-on trials, s after the state log started)", "", "```"]
        out += [f"{nm} +{e[0]:5.2f}  {e[1]}: {e[2]}" for nm, e in ev[:60]]
        out += ["```", ""]
    errs = [r for r in trials if r["outcome"] == "error"]
    if errs:
        out += ["## Errors", ""] + [f"- {r['name']}: {r.get('error')}" for r in errs] + [""]
    return "\n".join(out)


def link_models(out: Path) -> None:
    """The states logs repeat the same ~180 MB model.mjb: keep one copy, hard-link the rest."""
    first = None
    for m in sorted(out.glob("*.state/model.mjb")):
        if first is None:
            first = m
        elif not m.samefile(first) and m.stat().st_size == first.stat().st_size and m.read_bytes() == first.read_bytes():
            m.unlink()
            os.link(first, m)


def card(lines: list[tuple[str, int, str]], out: Path, tmp: Path, size: tuple[int, int]) -> None:
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    y, parts = 40, []
    for i, (text, sz, colour) in enumerate(lines):
        if text:
            parts.append(f"drawtext={f}textfile='{hl.textfile(tmp, f'{out.stem}.{i}', text)}':x=50:y={y}:fontsize={sz}:"
                         f"fontcolor={colour}:expansion=none")
        y += int(sz * 1.45)
    hl.ffmpeg("-f", "lavfi", "-i", f"color=c=0x0e1621:s={size[0]}x{size[1]}", "-vf", ",".join(parts) or "null",
              "-frames:v", "1", str(out))


def render_side(r: dict, out: Path, workspaces: Path, half: tuple[int, int]) -> tuple[Path, float, float, float] | None:
    """Raw replay of one trial from behind the goal: (mp4, clip seconds, shot time in the clip, result time in the clip)."""
    state = out / r["state_dir"]
    if not (state / "state.bin").exists():
        return None
    sl = hl.StateLog(state)
    t_shot = sl.sim_of_wall(r["wall_shot"])
    t0 = max(sl.first + 0.1, t_shot - PRE_S)
    t1 = min(sl.last - 0.1, sl.sim_of_wall(r["wall_end"]) + END_PAD_S, t_shot + MAX_CLIP_S - PRE_S)
    if t1 - t0 < 1.0:
        return None
    # behind the goal (team A defends world +x): looking down the pitch from beyond the goal line, the keeper in front
    cam = {"type": "free", "lookat": [4.2, 0.0, 0.3], "distance": 7.5, "azimuth": 180.0, "elevation": -17.0}
    if r.get("geometry") == "halfline":   # raised, further back: the whole path from the halfway line to the goal
        cam = {"type": "free", "lookat": [3.2, 0.0, 0.0], "distance": 13.5, "azimuth": 180.0, "elevation": -24.0}
    shot = {"t0": round(t0, 3), "t1": round(t1, 3), "speed": 1.0, "camera": cam, "trail_s": 3.0, "focus_robot": "robot_01"}
    work = out / "work"
    work.mkdir(exist_ok=True)
    sf = work / f"{r['name']}.shots.json"
    sf.write_text(json.dumps([shot]))
    raw = work / f"{r['name']}.raw.mp4"
    if not raw.exists():
        hl.W, hl.H = half
        hl.sim_replay(hl.container_state_dir(out / r["name"], workspaces), sf, raw, workspaces)
    dur = hl.replay_frames(shot["t0"], shot["t1"], 1.0) / hl.FPS
    return raw, dur, t_shot - t0, dur


def result_time(r: dict, t_shot_clip: float, dur: float) -> float:
    """Clip time at which the outcome is shown."""
    if r["outcome"] == "goal" and r.get("t_goal") is not None:
        return t_shot_clip + r["t_goal"]
    if r["outcome"] == "trapped-controlled" and r.get("t_trap_off") is not None:
        return t_shot_clip + r["t_trap_off"]
    if r["outcome"] == "deflected-out" and r.get("t_wide") is not None:
        return t_shot_clip + r["t_wide"]
    if r["outcome"] == "saved-deflected" and r.get("t_deflect") is not None:
        return t_shot_clip + r["t_deflect"] + 0.2
    return max(t_shot_clip + 1.5, dur - 2.0)


def render_pair(n: int, rows: dict[str, dict], out: Path, workspaces: Path, tmp: Path, half: tuple[int, int],
                dst: Path, cols: tuple[str, str] = CONDS, labels: dict[str, str] | None = None) -> Path | None:
    """One segment, two columns ``cols`` (keys of ``rows``; default trap OFF | ON). A row may carry ``_dir`` = the run dir it came from
    (``--vs-compare``: the earlier run's ON trial on the left)."""
    labels = labels or COND_TEXT
    clips = {}
    for cond in cols:
        r = rows.get(cond)
        c = render_side(r, r.get("_dir", out), workspaces, half) if r and r.get("outcome") != "error" else None
        if c is None:
            return None
        clips[cond] = c
    longest = max(c[1] for c in clips.values())
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    hw, hh = half
    top, bottom = 90, 56
    flt, inputs = [], []
    for i, cond in enumerate(cols):
        raw, dur, ts, _ = clips[cond]
        pad = longest - dur
        chain = f"[{i}:v]fps={hl.FPS},scale={hw}:{hh},setsar=1"
        if pad > 0.001:
            chain += f",tpad=stop_mode=clone:stop_duration={pad:.3f}"
        flt.append(chain + f"[v{i}]")
        inputs += ["-i", str(raw)]
    flt.append(f"[v0][v1]hstack=inputs=2,pad={2 * hw}:{hh + top + bottom}:0:{top}:color=0x0e1621[hs]")
    parts = []
    for i, cond in enumerate(cols):
        r = rows[cond]
        _, dur, ts, _ = clips[cond]
        x0 = i * hw
        t = lambda nm, s, c=cond, r=r: hl.textfile(tmp, f"{c}.{r['name']}.{nm}", s)
        trap_side = cond != "off"
        parts.append(f"drawtext={f}textfile='{t('lab', labels[cond])}':x={x0}+({hw}-text_w)/2:y=14:fontsize=34:"
                     f"fontcolor={'0xbfd3e6' if i == 0 else '0xffe28a'}:expansion=none")
        tr = result_time(r, ts, dur)
        good = r["outcome"] in GOOD
        res_text = OUTCOME_TEXT.get(r["outcome"], r["outcome"])
        if trap_side and r.get("release"):
            res_text = ("TRAPPED" if r["outcome"] == "trapped-controlled" else res_text) + f" \u2192 released ({r['release']})"
        parts.append(f"drawtext={f}textfile='{t('res', res_text)}':x={x0}+({hw}-text_w)/2:"
                     f"y=52:fontsize=30:fontcolor={'0x7CFC9A' if good else '0xff7a6b'}:{'box=1:boxcolor=black@0.5:boxborderw=6:'}"
                     f"expansion=none:enable='gte(t,{tr:.2f})'")
        if trap_side and r.get("t_trap_on") is not None:
            ta = ts + r["t_trap_on"]
            tb = ts + (r["t_trap_off"] if r.get("t_trap_off") is not None else dur)
            parts.append(f"drawtext={f}textfile='{t('trap', 'z01_trap ACTIVE')}':x={x0}+(({hw}-text_w)/2):y={top}+{hh}-text_h-14:"
                         f"fontsize=28:fontcolor=0xffe28a:{hl.BOX}:expansion=none:enable='between(t,{ta:.2f},{tb:.2f})'")
    r0 = rows["on"]
    if r0.get("geometry") == "halfline":
        cap = (f"shot {n}/{r0['shots']}   half line, origin y {r0['y']:+.1f} m   {r0['corner']} corner   {r0['speed']:.1f} m/s"
               f"   (left/right as the shooter sees the goal)")
    else:
        cap = (f"shot {n}/{r0['shots']}   {r0['speed']:.1f} m/s   from the {r0['side']}, {r0['from_keeper_m']:.1f} m out   "
               f"target y {r0['target_y']:+.2f} m")
    parts.append(f"drawtext={f}textfile='{hl.textfile(tmp, f'cap{n}', cap)}':x=(w-text_w)/2:y=h-text_h-14:fontsize=28:"
                 f"fontcolor=white:expansion=none")
    script = tmp / f"pair{n}.filter"
    script.write_text(";".join(flt) + f";[hs]{','.join(parts)}[out]")
    hl.ffmpeg(*inputs, "-filter_complex_script", str(script), "-map", "[out]", *hl.ENC, str(dst))
    return dst


def render(trials: list[dict], out: Path, workspaces: Path, a, prev: list[dict] | None = None) -> Path:
    """Title card, one two-column segment per shot, results card. ``a.vs_compare`` (needs ``prev`` = the ``--compare`` run): the columns
    are that run's trap-ON trial (left) and this run's (right) instead of OFF | ON."""
    vs = bool(getattr(a, "vs_compare", False) and prev)
    cols = ("prev", "on") if vs else CONDS
    labels = {"prev": f"{a.compare_label}", "on": TRAP_LABEL} if vs else COND_TEXT
    half = (960, 540)
    size = (2 * half[0], half[1] + 90 + 56)
    segs = []
    work = out / "work"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        png = tmp / "title.png"
        card([((f"Keeper vs the same shots: {a.compare_label} vs {TRAP_LABEL}" if vs else "Keeper vs the same shots: z01_trap OFF, then ON"), 50, "white"),
              (f"Brain {Path(a.brain_ws).name} (keeper-trap), zl_robot 1.2.28 + z01_trap v1.2, MuJoCo robocup_sim", 28, "0xbfd3e6"),
              ("", 20, "white"),
              ((f"One Z01 goalkeeper on its goal line, in PLAY. {a.shots} ground shots, {a.speed} m/s, from the halfway line: "
                f"{a.origins} origins left to right, each at the left then the right corner." if a.geometry == "halfline" else
                f"One Z01 goalkeeper on its goal line, in PLAY. {a.shots} seeded ground shots, {a.speed} m/s, from 3-6 m out."), 28, "white"),
              ((f"Both sides: strategy.gk_trap_enable = true.  Left: {a.compare_label}.  Right: {TRAP_LABEL}." if vs else
                "Left: strategy.gk_trap_enable = false (normal keeper).  Right: true (z01_trap stops the ball, then the keeper clears).")
               + (f"  Trap range gate gk_trap_max_range_m = {a.range_read:g} m." if getattr(a, "range_read", None) is not None else ""),
               26, "0xffe28a"),
              ("Each segment: the same shot on both sides, camera behind the goal, outcome captioned per side.", 28, "white")],
             png, tmp, size)
        title = work / "title.mp4"
        hl.ffmpeg("-loop", "1", "-framerate", str(hl.FPS), "-i", str(png), "-t", "5", "-vf", "format=yuv420p", *hl.ENC, str(title))
        segs.append(title)
        byn: dict[int, dict[str, dict]] = {}
        for r in trials:
            byn.setdefault(r["n"], {})[r["cond"]] = r
        if vs:
            cdir = Path(a.compare).resolve()
            for r in prev:
                if r["cond"] == "on" and r["n"] in byn:
                    byn[r["n"]]["prev"] = {**r, "_dir": cdir}
        for n in sorted(byn):
            dst = work / (f"vs{n:02d}.mp4" if vs else f"pair{n:02d}.mp4")
            p = render_pair(n, byn[n], out, workspaces, tmp, half, dst, cols, labels)
            if p:
                segs.append(p)
            else:
                print(f"[ktd] shot {n}: no replay for one side, skipped in the video", flush=True)
        png = tmp / "summary.png"
        if vs:
            lines = [(f"Results: same shots, {a.compare_label} vs {TRAP_LABEL}", 44, "white"), ("", 14, "white")]
            for lab, rs in ((a.compare_label, [r for r in prev if r["cond"] == "on"]), (TRAP_LABEL, [r for r in trials if r["cond"] == "on"])):
                cnt = {}
                for r in rs:
                    cnt[r["outcome"]] = cnt.get(r["outcome"], 0) + 1
                lines.append((f"{lab}: goals {cnt.get('goal', 0)}/{len(rs)}, stopped {sum(cnt.get(k, 0) for k in GOOD)}/{len(rs)}  ("
                              + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + ")", 26, "white"))
            lines += [("", 14, "white")]
            for n in sorted(byn):
                pv, on = byn[n].get("prev", {}), byn[n].get("on", {})
                lines.append((f"shot {n}: {on.get('speed', 0):.1f} m/s  {a.compare_label}: {pv.get('outcome', '-'):<19} {TRAP_LABEL}: {on.get('outcome', '-')}",
                              22, "0xbfd3e6"))
        else:
          lines = [("Results: same shots, trap OFF vs ON", 44, "white"), ("", 14, "white")]
          lines += [(s, 26, "white") for s in summary_lines(trials)]
          lines += [("", 14, "white")]
          for n in sorted(byn):
            off, on = byn[n].get("off", {}), byn[n].get("on", {})
            lines.append((f"shot {n}: {off.get('speed', 0):.1f} m/s  OFF {off.get('outcome', '-'):<19} ON {on.get('outcome', '-')}"
                          + (f" (trap +{on['t_trap_on']:.2f} s)" if on.get("t_trap_on") is not None else ""), 22, "0xbfd3e6"))
        card(lines, png, tmp, size)
        summ = work / "summary.mp4"
        hl.ffmpeg("-loop", "1", "-framerate", str(hl.FPS), "-i", str(png), "-t", "9", "-vf", "format=yuv420p", *hl.ENC, str(summ))
        segs.append(summ)
        comp = out / ("keeper_trap_drill_vs.mp4" if vs else "keeper_trap_drill.mp4")
        hl.concat(segs, comp)
    return comp


# ---- host orchestration ----------------------------------------------------------------------------------------------------
def bring_up(a) -> None:
    sh = str(ba.SIM)
    subprocess.run([sh, "down"], check=False)
    subprocess.run([sh, "up", "--field", "small", "--robots", a.robot, "--ball-source", "fov", "--headless", "--no-layout",
                    "--brain-ws-a", a.brain_ws], check=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="default results/keeper_trap_drill/<YYYYMMDD_HHMM>[_halfline]")
    ap.add_argument("--geometry", choices=("keeper", "halfline"), default="keeper",
                    help="keeper: seeded diagonal shots from wide (keeper_drill); halfline: from the halfway line, "
                         "--origins origins left to right, each at both goal corners")
    ap.add_argument("--origins", type=int, default=7, help="halfline: origins on the halfway line (shots = 2 x this)")
    ap.add_argument("--shots", type=int, default=8, help="keeper geometry: number of shots")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--speed", default=None, help="m/s: 5, 2.5-5 (random in range) or 2,3,4,5 (in turn); default 2.5-5 "
                    "(keeper geometry), 5 (halfline: fixed; measured ~3.2 m/s on arrival after ~7.7 m)")
    ap.add_argument("--robot", default="robot_01", help="team A's keeper")
    ap.add_argument("--brain-ws", default=str(ROOT.parent / "robotcup_combine"), help="built brain workspace (keeper-trap)")
    ap.add_argument("--settle", type=float, default=1.0, help="s the ball rests at the shot's origin")
    ap.add_argument("--watch", type=float, default=10.0, help="max s watched after the shot")
    ap.add_argument("--after", type=float, default=3.0, help="s watched after the trap policy ended")
    ap.add_argument("--trap-range", type=float, default=None, metavar="M",
                    help="ON block: set strategy.gk_trap_max_range_m to M at runtime (config 4.0), restored at the end")
    ap.add_argument("--on-note", default=None, help='extra words for the ON label, e.g. "early release"')
    ap.add_argument("--compare", default=None, metavar="DIR", help="an earlier run dir: its ON block is shown as a third column")
    ap.add_argument("--compare-label", default="previous ON")
    ap.add_argument("--vs-compare", action="store_true", help="video: the --compare run's trap-ON trials (left) vs this run's (right), no OFF column")
    ap.add_argument("--container", default=os.environ.get("ZL_CONTAINER", "zl-trap-sim"))
    ap.add_argument("--runtime", default=os.environ.get("ZL_RUNTIME", str(Path.home() / ".cache/zl_robot/1.2.28-robotedge")))
    ap.add_argument("--no-bringup", action="store_true", help="drive the sim that is already up; leave it up")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--drive", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--helper", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.brain_ws = str(Path(a.brain_ws).expanduser().resolve())
    if a.speed is None:
        a.speed = "5" if a.geometry == "halfline" else "2.5-5"
    if a.geometry == "halfline":
        a.shots = 2 * a.origins
    out = Path(a.out or ROOT / "results" / "keeper_trap_drill" /
               (time.strftime("%Y%m%d_%H%M") + ("_halfline" if a.geometry == "halfline" else "")
                + (f"_r{a.trap_range:g}" if a.trap_range is not None else ""))).resolve()
    if a.helper:
        helper_main(a.robot)
        return 0
    if a.drive:
        if not os.environ.get("KTD_REEXEC") and os.environ.get("ROS_DOMAIN_ID") != "10":
            cmd = scn.run_env(10) + "exec python3 " + " ".join(shlex.quote(x) for x in [str(Path(__file__).resolve())] + argv)
            os.execvpe("bash", ["bash", "-c", cmd], {**os.environ, "KTD_REEXEC": "1"})
        return drive(a, out)
    os.environ["ZL_CONTAINER"], os.environ["ZL_RUNTIME"] = a.container, a.runtime
    workspaces = ba.workspaces_root()
    out.mkdir(parents=True, exist_ok=True)
    if not a.render_only:
        if not a.no_bringup:
            bring_up(a)
        cmd = (f"cd {ba.CTR_ROOT} && python3 tools/strategy/keeper_trap_drill.py --drive --out "
               f"{shlex.quote(ba.container_path(out, workspaces))} --shots {a.shots} --seed {a.seed} --speed {a.speed} "
               f"--geometry {a.geometry} --origins {a.origins} "
               + (f"--on-note {shlex.quote(a.on_note)} " if a.on_note else "")
               + (f"--trap-range {a.trap_range:g} " if a.trap_range is not None else "") +
               f"--robot {a.robot} --brain-ws {shlex.quote(a.brain_ws)} --settle {a.settle} --watch {a.watch} --after {a.after}")
        subprocess.run([str(ba.SIM), "exec", cmd], check=False)
        if not a.no_bringup:
            subprocess.run([str(ba.SIM), "down"], check=False)
    if not (out / "trials.jsonl").exists():
        raise SystemExit(f"no trials in {out}")
    trials = load_trials(out)
    a.geometry = trials[0].get("geometry", "keeper")   # a rendered run's own geometry wins
    a.range_read = next((r.get("trap_range") for r in trials if r["cond"] == "on" and r.get("trap_range") is not None), None)
    note = next((r.get("on_note") for r in trials if r["cond"] == "on" and r.get("on_note")), None)
    if a.range_read is not None:
        COND_TEXT["on"] = f"trap ON ({TRAP_LABEL}, range {a.range_read:g} m" + (f", {note}" if note else "") + ")"
    prev = load_trials(Path(a.compare).resolve()) if a.compare else None
    (out / "summary.md").write_text(summary_md(trials, a, prev))
    print((out / "summary.md").read_text())
    if not a.render_only:
        link_models(out)
    if not a.no_render:
        print(f"[ktd] {render(trials, out, workspaces, a, prev)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
