#!/usr/bin/env python3
"""Ball-trap drills for a receive/trap policy (default z01_trap) on ONE robot, graded and recorded.

  ZL_RUNTIME=<release copy with the policy, tools/install_policy.sh> docker/sim.sh start
  docker/sim.sh exec 'cd zl_robocup_sim && Z01_TRAP_BALL_SEEN=relay ./robocup_sim up --role sim --robots robot_05 --headless --ball-source fov'
  docker/sim.sh exec 'cd zl_robocup_sim && Z01_TRAP_BALL_SEEN=relay ./robocup_sim up --role control --robots robot_05'
  docker/sim.sh sim standup
  python3 tools/strategy/trap_drill.py --trials 12 --out results/trap_drill/<date>

No brain: this tool drives the robot through the runtime's own interfaces, like policy_showcase.py. Per trial it gets
robot_05 standing on the walk policy, teleports robot and ball, starts the sim's state log, switches to the trap policy,
rolls the ball (/sim/set_ball_twist) and watches for --watch seconds, then puts the robot back on the walk policy.
The robot is team B: it attacks the +x goal (x = 7), which the sim relay gives the policy as
perception/target_destination: the trap target is always the opponent goal.

Drills (world frame, 14 x 9 m pitch):
  A  "training-like": robot anywhere in x -1..4, facing the ball (+-15 deg); the ball 3-6 m away from any side, rolled
     at the robot with a lateral miss of up to 0.6 m, arriving at 1.0-2.5 m/s. The turn from the incoming ball to the
     goal is whatever the draw gives (as in training: all turn angles).
  B  "forward pass": robot near the halfway line (x -0.5..1, y -1.5..1.5) looking back at its own half; the ball 5-7 m
     behind it, passed forward at it +-10 deg, arriving at 1.0-2.5 m/s. The goal is behind the robot: it must receive
     and turn about 180 deg.

The launch speed comes from the sim ball's measured roll-out: a set twist v0 drops to about 0.71 v0 within 0.3 m
(slide -> roll), then decelerates at about 0.24 m/s^2.

Grading (MODEL.md of the policy, from ground truth): success = the ball came within TOUCH_DIST of the robot, and then,
held for HOLD_S: ball speed < 0.5 m/s, 0.25-1.0 m ahead along the goal direction and within 0.3 m of that line, the
robot facing the goal within 20 deg, not fallen. Foot-vs-body touch is not graded (no contact data from the sim).
Failure kinds: fell, missed (never reached), too_fast, not_ahead (ball not in the box), heading.

Pushes (--push before|after|mix, robustness test): one seeded shove per trial through /sim/push_robot_0N, a
horizontal force on the torso 0.15 m above its centre of mass (as the trap training's clash event), --push-f N for
--push-dur s, in a random direction. "before" = when the ball is --push-lead s from its closest approach to the robot,
"after" = --push-delay s after the touch, "mix" = odd trials before, even trials after. Same seed = same pushes, so
two policies can be compared trial by trial.

Hand-offs (--handoff-in / --handoff-out, brain-switch stress test): the robocup brain moves the GK from the walk policy
to the trap policy while it walks, and back to the walk policy right after the intercept. --handoff-in: before the
switch to the trap model the robot walks on z01_pa_walk (seeded cmd_vel, vx -0.3..0.5, vy -0.3..0.3, wz -0.6..0.6 for
0.8-1.6 s), and the switch comes without stopping first. --handoff-out: 0.05-0.5 s after the first touch (roll + 6 s if
never touched) the robot is switched back to z01_pa_walk and watched for --after-handoff s: a fall after the switch
(alt < FALL_ALT or z01_amp_recovery) gives the verdict fell_after_handoff, which wins over success; otherwise the trap
verdict is the one from the state up to the switch. Own seed stream, so ball plans and pushes stay the same; usable with
--push.

Output (--out, under this repo): trials.jsonl, summary.md, <drill><n>.mp4 per trial, z01_trap_robocup_sim.mp4
(compilation: title card, drill A, drill B, results card) and work/ (state logs, raw renders).
--drive is the container side (ROS); --render-only redoes the videos from an earlier run.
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

HOME = "z01_pa_walk"
RECOVERY = "z01_amp_recovery"
GOAL = (7.0, 0.0)
HALF_L, HALF_W = 7.0, 4.5
# sim ball roll-out (measured on Z01_std_robocup.xml): slide -> roll keeps ROLL_K of v0, then DECEL m/s^2
ROLL_K, DECEL, SLIDE_D = 0.71, 0.24, 0.3
TOUCH_DIST = 0.5        # m, robot base to ball centre
SPEED_OK, AHEAD = 0.5, (0.25, 1.0)
LAT_OK, HEAD_OK = 0.3, math.radians(20.0)
HOLD_S = 0.3
FALL_ALT = 0.55
WATCH_S = 9.0
PRE_ROLL_S = 0.8        # s on the trap policy with the ball still, before the roll
AFTER_S = 1.2           # s recorded after success / a fall
TITLE = [""]
BALL_NOTE = ["camera-FOV ball"]   # footer text for the ball source (--ball-note)
LABEL = ["z01_trap v1.0"]         # footer text naming the policy (--label)
PUSH = {"mode": "none", "f": (40.0, 160.0), "dur": (0.1, 0.35), "lead": (0.2, 0.9), "delay": (0.1, 0.6)}
HANDOFF = {"in": False, "out": False, "after": 3.0}   # --handoff-in / --handoff-out / --after-handoff
DRILL_TEXT = {"A": "Drill A: ball rolled at the robot (training-like)",
              "B": "Drill B: forward pass from own half, robot at halfway line",
              "W": "Drill W: wide ball path, passing 1-3 m to the side"}


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def launch_speed(dist: float, arrive: float) -> float:
    """Set-twist speed so the ball still has `arrive` m/s after `dist` m."""
    v_roll = math.sqrt(arrive ** 2 + 2 * DECEL * max(0.0, dist - SLIDE_D))
    return v_roll / ROLL_K


def in_pitch(x: float, y: float, m: float = 0.4) -> bool:
    return abs(x) < HALF_L - m and abs(y) < HALF_W - m


def plan_trial(drill: str, n: int, seed: int) -> dict:
    rng = random.Random(f"{seed}/{drill}/{n}")
    for _ in range(1000):
        if drill == "A":
            rx, ry = rng.uniform(-1.0, 4.0), rng.uniform(-2.5, 2.5)
            come = rng.uniform(-math.pi, math.pi)          # direction the ball comes FROM, seen from the robot
            dist = rng.uniform(3.0, 6.0)
            miss = rng.uniform(-0.6, 0.6)
            face_err = math.radians(rng.uniform(-15, 15))
        elif drill == "W":  # wide ball paths: the ball passes 1-3 m to one side (the robot must move across to intercept)
            rx, ry = rng.uniform(-1.0, 4.0), rng.uniform(-2.0, 2.0)
            come = rng.uniform(-math.pi, math.pi)
            dist = rng.uniform(5.0, 8.0)
            miss = rng.choice((-1.0, 1.0)) * rng.uniform(1.0, 3.0)
            face_err = math.radians(rng.uniform(-15, 15))
        else:
            rx, ry = rng.uniform(-0.5, 1.0), rng.uniform(-1.5, 1.5)
            dist = rng.uniform(5.0, 7.0)
            come = math.pi + rng.uniform(-0.25, 0.25)       # from the own half (-x)
            miss = 0.0
            face_err = math.radians(rng.uniform(-10, 10))
        bx, by = rx + dist * math.cos(come), ry + dist * math.sin(come)
        if not in_pitch(bx, by) or not in_pitch(rx, ry, 1.0):
            continue
        # aim: at the robot, offset sideways by `miss`; drill B: +-10 deg off the line to the robot
        aim = math.atan2(ry - by, rx - bx)
        if drill in ("A", "W"):
            aim += math.atan2(miss, dist)
        else:
            aim += math.radians(rng.uniform(-10, 10))
        arrive = rng.uniform(1.0, 2.5)
        v0 = launch_speed(dist, arrive)
        theta = wrap(come + face_err)
        goal_dir = math.atan2(GOAL[1] - ry, GOAL[0] - rx)
        turn = math.degrees(abs(wrap(goal_dir - (come))))   # from facing the ball to facing the goal
        return {"drill": drill, "n": n, "robot": [round(rx, 3), round(ry, 3), round(theta, 3)],
                "ball": [round(bx, 3), round(by, 3)], "dist": round(dist, 2), "aim": round(aim, 4),
                "v0": round(v0, 3), "arrive": round(arrive, 2), "miss": round(miss, 2), "turn_deg": round(turn)}
    raise RuntimeError("no trial fits the pitch")


def push_plan(drill: str, n: int, seed: int) -> dict | None:
    """The seeded shove of one trial (None without --push). Its own random stream: the ball plan stays the same."""
    mode = PUSH["mode"]
    if mode == "none":
        return None
    rng = random.Random(f"{seed}/push/{drill}/{n}")
    when = mode if mode != "mix" else ("before" if n % 2 else "after")
    return {"when": when, "f": round(rng.uniform(*PUSH["f"]), 1), "dur": round(rng.uniform(*PUSH["dur"]), 3),
            "dir": round(rng.uniform(-math.pi, math.pi), 3),
            "lead": round(rng.uniform(*PUSH["lead"]), 2), "delay": round(rng.uniform(*PUSH["delay"]), 2)}


def handoff_plan(drill: str, n: int, seed: int) -> dict | None:
    """The seeded policy hand-offs of one trial (None without --handoff-in / --handoff-out). Its own random stream."""
    if not (HANDOFF["in"] or HANDOFF["out"]):
        return None
    rng = random.Random(f"{seed}/handoff/{drill}/{n}")
    walk = {"dur": round(rng.uniform(0.8, 1.6), 2), "vx": round(rng.uniform(-0.3, 0.5), 3),
            "vy": round(rng.uniform(-0.3, 0.3), 3), "wz": round(rng.uniform(-0.6, 0.6), 3)}
    delay = round(rng.uniform(0.05, 0.5), 3)
    return {"in": walk if HANDOFF["in"] else None, "out": {"delay": delay} if HANDOFF["out"] else None}


def with_handoff(plan: dict, drill: str, n: int, seed: int) -> dict:
    h = handoff_plan(drill, n, seed)
    if h is not None:
        plan["handoff"] = h
    return plan


def parse_range(s: str) -> tuple[float, float]:
    a, b = (float(v) for v in s.split(","))
    return a, b


# ---- driving (inside the container, ROS) ------------------------------------------------------------------------------
def ros_env_ok() -> bool:
    try:
        import rclpy  # noqa: F401
        from robot_interfaces.srv import SwitchRlModel  # noqa: F401
        return os.environ.get("ROS_DOMAIN_ID") == "10"
    except ImportError:
        return False


def reexec_with_ros(argv: list[str]) -> None:
    import scenario
    cmd = scenario.run_env(10) + "exec python3 " + " ".join(shlex.quote(a) for a in [str(Path(__file__).resolve())] + argv)
    os.execvpe("bash", ["bash", "-c", cmd], {**os.environ, "TRAP_DRILL_REEXEC": "1"})


class Watch:
    """Ball and robot from ground truth, graded every tick."""

    def __init__(self):
        self.balls: list[tuple[float, float, float]] = []   # (monotonic, x, y)
        self.touched_t = None
        self.ok_since = None
        self.success_t = None
        self.fell_t = None
        self.min_dist = 1e9
        self.last = {}

    def speed(self) -> float:
        b = self.balls
        if len(b) < 2:
            return 0.0
        t1, x1, y1 = b[-1]
        j = len(b) - 1
        while j > 0 and t1 - b[j][0] < 0.1:
            j -= 1
        t0, x0, y0 = b[j]
        return math.hypot(x1 - x0, y1 - y0) / max(1e-3, t1 - t0)

    def update(self, now: float, pose, ball, alt, model) -> dict:
        rx, ry, th = pose
        bx, by = ball
        d = math.hypot(bx - rx, by - ry)
        self.min_dist = min(self.min_dist, d)
        if self.touched_t is None and d < TOUCH_DIST:
            self.touched_t = now
        g = math.atan2(GOAL[1] - ry, GOAL[0] - rx)
        ux, uy = math.cos(g), math.sin(g)
        along = (bx - rx) * ux + (by - ry) * uy
        lat = abs(-(bx - rx) * uy + (by - ry) * ux)
        herr = wrap(th - g)
        v = self.speed()
        fallen = (alt is not None and alt < FALL_ALT) or model == RECOVERY
        if fallen and self.fell_t is None:
            self.fell_t = now
        ok = (self.touched_t is not None and v < SPEED_OK and AHEAD[0] <= along <= AHEAD[1] and lat <= LAT_OK
              and abs(herr) <= HEAD_OK and not fallen)
        if ok:
            self.ok_since = self.ok_since or now
            if self.success_t is None and now - self.ok_since >= HOLD_S:
                self.success_t = now
        else:
            self.ok_since = None
        self.last = {"dist": d, "speed": v, "along": along, "lat": lat, "herr_deg": math.degrees(herr), "fallen": fallen}
        return self.last

    def verdict(self) -> str:
        if self.success_t is not None:
            return "success"
        if self.fell_t is not None:
            return "fell"
        if self.touched_t is None:
            return "missed"
        L = self.last
        if L["speed"] >= SPEED_OK:
            return "too_fast"
        if not (AHEAD[0] <= L["along"] <= AHEAD[1] and L["lat"] <= LAT_OK):
            return "not_ahead"
        return "heading"


def drive_trial(rig, plan: dict, model: str, work: Path, watch_s: float) -> dict:
    import threading
    from geometry_msgs.msg import Point, Vector3
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    name = f"{plan['drill']}{plan['n']:02d}"
    state_dir = work / f"{name}.state"
    w = Watch()
    sub = rig.node.create_subscription(Point, "/sim/ball_pose", lambda m: w.balls.append((time.monotonic(), m.x, m.y)),
                                       QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    try:
        print(f"[trap] {name}: standing, placing {plan}", flush=True)
        rig.ensure_standing(HOME)
        rig.place(plan["robot"], tuple(plan["ball"]))
        rig.spin(0.8)
        rig.ensure_standing(HOME, 30.0)
        rig.place(plan["robot"], tuple(plan["ball"]))   # again: the walk policy may have stepped while settling
        push = plan.get("push")
        pub_push = rig.node.create_publisher(Vector3, f"/sim/push_robot_0{int(rig.robot[-2:])}", 10) if push else None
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
        rig.spin(0.3)
        ho = plan.get("handoff") or {}
        wall_walk = None
        wk = ho.get("in")
        if wk:   # hand-off in: walk on the walk policy, then switch to the trap model without stopping
            wall_walk = time.time()
            print(f"[trap] {name}: WALK vx {wk['vx']} vy {wk['vy']} wz {wk['wz']} for {wk['dur']} s", flush=True)
            t_walk = time.monotonic()
            while time.monotonic() - t_walk < wk["dur"]:
                rig.cmd_vel(wk["vx"], wk["vy"], wk["wz"])
                rig.spin(0.05)
        wall_switch = time.time()
        if wk:
            stop_pub = threading.Event()

            def keep_walking():
                while not stop_pub.is_set():
                    rig.cmd_vel(wk["vx"], wk["vy"], wk["wz"])
                    stop_pub.wait(0.05)
            th_pub = threading.Thread(target=keep_walking, daemon=True)
            th_pub.start()
            try:
                ok, msg = rig.switch_model(model)
            finally:
                stop_pub.set()
                th_pub.join(1.0)
                rig.cmd_vel(0.0, 0.0, 0.0)
        else:
            ok, msg = rig.switch_model(model)
        if not ok:
            raise RuntimeError(f"switch to {model} failed: {msg}")
        rig.spin(PRE_ROLL_S)
        # roll: the twist re-set at 20 Hz for 0.3 s (as the calibration)
        vx, vy = plan["v0"] * math.cos(plan["aim"]), plan["v0"] * math.sin(plan["aim"])
        wall_roll = time.time()
        t_roll = time.monotonic()
        while time.monotonic() - t_roll < 0.3:
            rig.pub_twist.publish(Vector3(x=vx, y=vy, z=0.0))
            rig.spin(0.05)
        w.balls = [b for b in w.balls if b[0] >= t_roll]
        tl = []
        t_end = time.monotonic() + watch_s
        hand_out = ho.get("out")
        if hand_out:   # the hand-off (<= roll + 6 s) and its after-window must fit
            t_end = max(t_end, t_roll + 6.0 + 0.6 + HANDOFF["after"] + 1.0)
        snap = None             # trap grading at the hand-off-out moment
        handed_at = None        # monotonic, when the switch to the walk model returned
        handoff_out_t = wall_handoff_out = None
        fell_after = False
        stop_at = None
        next_row = time.monotonic()
        pushed = None
        while True:
            now = time.monotonic()
            if now >= t_end or (stop_at is not None and now >= stop_at):
                break
            rig.spin(0.02)
            s = rig.st
            if not (s["pose"] and w.balls):
                continue
            m = w.update(now, s["pose"], w.balls[-1][1:], s["alt"], s["model"])
            if push and pushed is None:
                fire = now - t_roll > 6.0   # fallback: the moment never came
                if push["when"] == "after":
                    fire |= w.touched_t is not None and now - w.touched_t >= push["delay"]
                else:   # before: the ball is push["lead"] s from its closest approach (or already touched)
                    fire |= w.touched_t is not None
                    b = w.balls
                    j = len(b) - 1
                    while j > 0 and b[-1][0] - b[j][0] < 0.1:
                        j -= 1
                    dt = b[-1][0] - b[j][0]
                    if dt > 0.05:
                        vx_, vy_ = (b[-1][1] - b[j][1]) / dt, (b[-1][2] - b[j][2]) / dt
                        rx_, ry_ = b[-1][1] - s["pose"][0], b[-1][2] - s["pose"][1]
                        vv, rv = vx_ * vx_ + vy_ * vy_, rx_ * vx_ + ry_ * vy_
                        fire |= vv > 0.04 and rv < 0 and -rv / vv <= push["lead"]
                if fire:
                    fx, fy = push["f"] * math.cos(push["dir"]), push["f"] * math.sin(push["dir"])
                    for _ in range(2):
                        pub_push.publish(Vector3(x=fx, y=fy, z=push["dur"]))
                    pushed = {"wall": time.time(), "t": round(now - t_roll, 2),
                              "touched": w.touched_t is not None}
                    print(f"[trap] {name}: PUSH {push['f']:.0f} N {push['dur']:.2f} s at +{pushed['t']} s "
                          f"(touched {pushed['touched']})", flush=True)
            if hand_out:
                if snap is None:
                    if (w.touched_t is not None and now - w.touched_t >= hand_out["delay"]) or now - t_roll > 6.0:
                        snap = {"verdict": w.verdict(), "success_t": w.success_t, "fell_t": w.fell_t,
                                "final": dict(w.last)}
                        handoff_out_t = round(now - t_roll, 2)
                        wall_handoff_out = time.time()
                        ok, msg = rig.switch_model(HOME)
                        if not ok:
                            raise RuntimeError(f"hand-off to {HOME} failed: {msg}")
                        handed_at = time.monotonic()
                        print(f"[trap] {name}: TRAP -> WALK at +{handoff_out_t} s (trap so far: {snap['verdict']})",
                              flush=True)
                else:
                    if snap["fell_t"] is None and ((s["alt"] is not None and s["alt"] < FALL_ALT)
                                                   or s["model"] == RECOVERY):
                        fell_after = True
                    if now >= handed_at + HANDOFF["after"]:
                        break
            elif stop_at is None and (w.success_t is not None or w.fell_t is not None):
                stop_at = now + AFTER_S
            if now >= next_row:
                tl.append({"wall": time.time(), "model": s["model"], "alt": s["alt"], "pose": s["pose"],
                           "ball": list(w.balls[-1][1:]), **{k: round(v, 3) if isinstance(v, float) else v
                                                             for k, v in m.items()}})
                next_row += 0.1
        wall_end = time.time()
        rig.spin(0.3)
        rig.statelog("stop")
        verdict = w.verdict()
        success_t = w.success_t
        if snap is not None:   # trap verdict from the state up to the hand-off
            verdict, success_t = snap["verdict"], snap["success_t"]
            if fell_after:
                verdict = "fell_after_handoff"
        res = {**plan, "name": name, "verdict": verdict, "model": model,
               "t_touch": None if w.touched_t is None else round(w.touched_t - t_roll, 2),
               "t_success": None if success_t is None else round(success_t - t_roll, 2),
               "min_dist": round(w.min_dist, 2), "final": {k: round(v, 3) if isinstance(v, float) else v
                                                           for k, v in w.last.items()},
               "wall_switch": wall_switch, "wall_roll": wall_roll, "wall_end": wall_end,
               "state_dir": f"{name}.state", "timeline": tl, "pushed": pushed}
        if wall_walk is not None:
            res["wall_walk"] = wall_walk
        if hand_out:
            res.update(handoff_out_t=handoff_out_t, wall_handoff_out=wall_handoff_out, fell_after_handoff=fell_after,
                       trap_verdict=snap["verdict"] if snap else None)
            if not snap:
                res["handoff_out_t"] = None
        print(f"[trap] {name}: {verdict.upper()} touch {res['t_touch']} success {res['t_success']} "
              f"final {res['final']}", flush=True)
        return res
    finally:
        rig.node.destroy_subscription(sub)
        if plan.get("push"):
            try:
                rig.node.destroy_publisher(pub_push)
            except Exception:
                pass
        try:
            rig.switch_model(HOME)
        except Exception:
            pass


def drive(args, out: Path) -> int:
    import rclpy
    import policy_showcase as ps
    rclpy.init()
    rig = ps.Rig(args.robot)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    jl = out / "trials.jsonl"
    done = set()
    if jl.exists():
        done = {json.loads(ln)["name"] for ln in jl.read_text().splitlines() if ln.strip()}
    try:
        rig.wait_for(lambda: rig.st["state"] and rig.st["model"] and rig.st["alt"] is not None
                     and rig.st["pose"] is not None and rig.st["ball"] is not None, 30.0,
                     "no state / rl_manager status / IMU / ground truth: is the sim up with control?")
        for drill in args.drills:
            for n in range(1, args.trials + 1):
                plan = plan_trial(drill, n, args.seed)
                plan["push"] = push_plan(drill, n, args.seed)
                with_handoff(plan, drill, n, args.seed)
                name = f"{drill}{n:02d}"
                if name in done:
                    continue
                try:
                    res = drive_trial(rig, plan, args.model, work, args.watch)
                except Exception as e:   # noqa: BLE001 - one broken trial must not end the run
                    print(f"[trap] {name}: ERROR {e}", flush=True)
                    rig.statelog("stop")
                    res = {**plan, "name": name, "verdict": "error", "error": str(e)}
                with jl.open("a") as f:
                    f.write(json.dumps(res) + "\n")
    finally:
        rig.statelog("stop")
        rig.node.destroy_node()
        rclpy.shutdown()
    return 0


# ---- rendering (host) -------------------------------------------------------------------------------------------------
VERDICT_TEXT = {"success": "TRAPPED", "fell": "FELL", "missed": "MISSED THE BALL", "too_fast": "NOT STOPPED",
                "not_ahead": "BALL NOT IN FRONT", "heading": "NOT FACING GOAL", "error": "ERROR",
                "fell_after_handoff": "FELL AFTER SWITCH TO WALK"}


def load_trials(out: Path) -> list[dict]:
    rows = {}
    for ln in (out / "trials.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[r["name"]] = r
    return sorted(rows.values(), key=lambda r: (r["drill"], r["n"]))


def render_trial(r: dict, robot: str, out: Path, workspaces: Path, tmp: Path) -> Path | None:
    work = out / "work"
    state = work / r["state_dir"] if r.get("state_dir") else None
    if not state or not (state / "state.bin").exists():
        return None
    sl = hl.StateLog(state)
    t0 = max(sl.first + 0.2, sl.sim_of_wall(r.get("wall_walk") or r["wall_switch"]) - 0.3)
    t1 = min(sl.last - 0.2, sl.sim_of_wall(r["wall_end"]))
    if t1 - t0 < 1.0:
        return None
    # camera, tracking the robot (MuJoCo azimuth = the direction the camera looks): drill A looks toward the opponent
    # goal from high up (the ball can come from any side), drill B is side-on (pass from the left, goal on the right)
    rx, ry, _ = r["robot"]
    g = math.degrees(math.atan2(GOAL[1] - ry, GOAL[0] - rx))
    cam = ({"distance": 7.0, "azimuth": g, "elevation": -48.0} if r["drill"] in ("A", "W")
           else {"distance": 7.5, "azimuth": g + 90.0, "elevation": -30.0})
    shots = [{"t0": round(t0, 3), "t1": round(t1, 3), "speed": 1.0, "camera": {"type": "track", "body": robot, **cam}}]
    sf = work / f"{r['name']}.shots.json"
    sf.write_text(json.dumps(shots))
    raw = work / f"{r['name']}.raw.mp4"
    if not raw.exists():
        hl.sim_replay(hl.container_state_dir(work / r["name"], workspaces), sf, raw, workspaces)
    dur = hl.replay_frames(shots[0]["t0"], shots[0]["t1"], 1.0) / hl.FPS
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    k = r["name"]
    txt = lambda nm, s: hl.textfile(tmp, f"{k}.{nm}", s)
    clip_t = lambda wall: sl.sim_of_wall(wall) - t0
    title = f"{DRILL_TEXT[r['drill']]}  -  trial {r['n']}"
    sub = (f"ball {r['dist']:.1f} m away, arrives ~{r['arrive']:.1f} m/s"
           + (f", aimed {r['miss']:+.1f} m off" if r["drill"] in ("A", "W") else "")
           + f"; turn to goal {r['turn_deg']} deg")
    parts = [f"drawtext={f}textfile='{txt('t', title)}':x=14:y=14:fontsize=30:{hl.BOX}:expansion=none",
             f"drawtext={f}textfile='{txt('s', sub)}':x=14:y=62:fontsize=24:{hl.BOX}:expansion=none",
             f"drawtext={f}textfile='{txt('m', LABEL[0] + ' | zl_robot 1.2.28 robocup_sim | ' + BALL_NOTE[0] + ' | target: opponent goal (' + ('ahead' if r['drill'] == 'A' else 'right') + ')')}'"
             f":x=14:y=h-text_h-14:fontsize=22:{hl.BOX}:expansion=none"]
    tr = clip_t(r["wall_roll"])
    pu = r.get("pushed")
    if pu and r.get("push"):
        tp = clip_t(pu["wall"])
        ptxt = f"PUSH {r['push']['f']:.0f} N for {r['push']['dur']:.2f} s ({'after the touch' if pu['touched'] else 'before arrival'})"
        parts.append(f"drawtext={f}textfile='{txt('p', ptxt)}':x=(w-text_w)/2:y=h*0.32:fontsize=40:fontcolor=0xffb347:"
                     f"box=1:boxcolor=black@0.6:boxborderw=10:expansion=none:enable='gte(t,{tp:.2f})*lt(t,{tp + 1.5:.2f})'")
    hk = (r.get("handoff") or {}).get("in")
    if hk:
        ts = clip_t(r["wall_switch"])
        wtxt = f"WALK -> TRAP (walking vx {hk['vx']:+.2f} vy {hk['vy']:+.2f} wz {hk['wz']:+.2f})"
        parts.append(f"drawtext={f}textfile='{txt('hi', wtxt)}':x=(w-text_w)/2:y=h*0.42:fontsize=40:fontcolor=0xffb347:"
                     f"box=1:boxcolor=black@0.6:boxborderw=10:expansion=none:enable='gte(t,{ts:.2f})*lt(t,{ts + 1.5:.2f})'")
    if r.get("wall_handoff_out"):
        th_ = clip_t(r["wall_handoff_out"])
        parts.append(f"drawtext={f}textfile='{txt('ho', 'TRAP -> WALK')}':x=(w-text_w)/2:y=h*0.42:fontsize=40:"
                     f"fontcolor=0xffb347:box=1:boxcolor=black@0.6:boxborderw=10:expansion=none:"
                     f"enable='gte(t,{th_:.2f})*lt(t,{th_ + 1.5:.2f})'")
    parts.append(f"drawtext={f}textfile='{txt('r', 'ball rolled')}':x=(w-text_w)/2:y=h-96:fontsize=28:{hl.BOX}:"
                 f"expansion=none:enable='gte(t,{tr:.2f})*lt(t,{tr + 1.2:.2f})'")
    v = r["verdict"]
    t_res = tr + (r["t_success"] if v == "success" and r.get("t_success") is not None else 0.0)
    if v != "success":
        t_res = max(tr, dur - 1.5)
    colour = "0x7CFC9A" if v == "success" else "0xff7a6b"
    extra = f"  ({r['t_success']:.1f} s)" if v == "success" else ""
    parts.append(f"drawtext={f}textfile='{txt('v', VERDICT_TEXT.get(v, v) + extra)}':x=(w-text_w)/2:y=h*0.2:"
                 f"fontsize=64:fontcolor={colour}:box=1:boxcolor=black@0.6:boxborderw=12:expansion=none:"
                 f"enable='gte(t,{t_res:.2f})'")
    clip = out / f"{r['name']}.mp4"
    hl.ffmpeg("-i", str(raw), "-vf", "tpad=stop_mode=clone:stop_duration=1.0," + ",".join(parts), *hl.ENC, str(clip))
    return clip


def rate(rows: list[dict]) -> str:
    n = len(rows)
    k = sum(r["verdict"] == "success" for r in rows)
    return f"{k}/{n} ({100 * k / n:.0f} %)" if n else "-"


def summary_lines(trials: list[dict]) -> list[str]:
    out = []
    for d in sorted({r["drill"] for r in trials}):
        rows = [r for r in trials if r["drill"] == d]
        kinds = {}
        for r in rows:
            kinds[r["verdict"]] = kinds.get(r["verdict"], 0) + 1
        out.append(f"{DRILL_TEXT[d]}: {rate(rows)} trapped")
        out.append("   " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
        ho = [r for r in rows if r.get("handoff")]
        if ho:
            outs = [r for r in ho if (r["handoff"] or {}).get("out")]
            txt = f"   hand-offs: {len(ho)} trials, {sum(1 for r in ho if r['handoff'].get('in'))} walking in"
            if outs:
                txt += (f", {len(outs)} back to walk: {sum(1 for r in outs if r.get('fell_after_handoff'))} fell after"
                        f" the switch, trap ok before it {sum(1 for r in outs if r.get('trap_verdict') == 'success')}")
            out.append(txt)
    return out


def render(trials: list[dict], robot: str, out: Path, workspaces: Path) -> Path:
    parts = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        work = out / "work"
        png = tmp / "title.png"
        hl.card_png([(TITLE[0], 44, "white"),
                     ("zl_robot 1.2.28 runtime (robot_rl_manager adapter), MuJoCo, 14 x 9 m pitch", 28, "0xbfd3e6"),
                     ("", 20, "white"),
                     (f"One Z01 (team B, attacks the +x goal). Ball: {BALL_NOTE[0]}.", 26, "white"),
                     ("Target direction = perception/target_destination = the opponent goal, always.", 26, "white"),
                     ("", 20, "white"),
                     ("Drill A: ball rolled at the robot from any side, 3-6 m, arriving 1.0-2.5 m/s", 26, "0xffe28a"),
                     ("Drill B: forward pass from own half to a robot at the halfway line (turn ~180 deg)", 26, "0xffe28a"),
                     ("", 20, "white"),
                     ("Success: ball < 0.5 m/s, 0.25-1.0 m in front toward goal, robot facing goal < 20 deg", 24, "0xbfd3e6")],
                    png, tmp)
        parts.append(work / "title.mp4")
        hl.card_clip(png, 6.0, parts[-1])
        for d in sorted({r["drill"] for r in trials}):
            rows = [r for r in trials if r["drill"] == d]
            png = tmp / f"intro_{d}.png"
            hl.card_png([(DRILL_TEXT[d], 40, "white"), ("", 20, "white"),
                         (f"{len(rows)} seeded trials: {rate(rows)} trapped", 32, "0xffe28a")], png, tmp)
            parts.append(work / f"intro_{d}.mp4")
            hl.card_clip(png, 3.0, parts[-1])
            for r in rows:
                c = render_trial(r, robot, out, workspaces, tmp)
                if c:
                    parts.append(c)
        png = tmp / "summary.png"
        lines = [("Results", 44, "white"), ("", 16, "white")]
        lines += [(s, 26, "white") for s in summary_lines(trials)]
        lines += [("", 16, "white")]
        lines += [(f"{r['name']}: {r['verdict']:<10} turn {r['turn_deg']:>3} deg, arrive {r['arrive']:.1f} m/s"
                   + (f", push {r['push']['f']:.0f} N {r['push']['when']}" if r.get("push") else "")
                   + (", walk->trap" if (r.get("handoff") or {}).get("in") else "")
                   + (f", trap->walk +{r['handoff_out_t']} s" if r.get("handoff_out_t") is not None else "")
                   + (f", trapped in {r['t_success']:.1f} s" if r.get("t_success") else ""), 18, "0xbfd3e6")
                  for r in trials]
        hl.card_png(lines, png, tmp, mono=True)
        parts.append(work / "summary.mp4")
        hl.card_clip(png, 8.0, parts[-1])
        comp = out / "z01_trap_robocup_sim.mp4"
        hl.concat(parts, comp)
    return comp


def summary_md(trials: list[dict]) -> str:
    out = ["# z01_trap in robocup_sim", ""] + [f"- {s.strip()}" for s in summary_lines(trials)] + [
        "", "| trial | verdict | turn deg | dist m | arrive m/s | touch s | trapped s | final speed | along | lat | heading err |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in trials:
        fi = r.get("final") or {}
        g = lambda k: f"{fi[k]:.2f}" if isinstance(fi.get(k), (int, float)) else "-"
        out.append(f"| {r['name']} | {r['verdict']} | {r['turn_deg']} | {r['dist']} | {r['arrive']} | {r.get('t_touch')} "
                   f"| {r.get('t_success')} | {g('speed')} | {g('along')} | {g('lat')} | {g('herr_deg')} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "trap_drill" / time.strftime("%Y%m%d")))
    ap.add_argument("--trials", type=int, default=12, help="trials per drill")
    ap.add_argument("--drills", default="AB")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="z01_trap")
    ap.add_argument("--robot", default="robot_05")
    ap.add_argument("--watch", type=float, default=WATCH_S)
    ap.add_argument("--ball-note", default=BALL_NOTE[0], help="footer text naming the ball source")
    ap.add_argument("--label", default=LABEL[0], help="footer text naming the policy")
    ap.add_argument("--title", default="z01_trap v1.0 in Zoomlion robocup_sim", help="title card headline")
    ap.add_argument("--push", default="none", choices=("none", "before", "after", "mix"),
                    help="one seeded shove per trial: before the ball arrives, after the touch, or alternating")
    ap.add_argument("--push-f", default="40,160", help="push force range, N")
    ap.add_argument("--push-dur", default="0.1,0.35", help="push duration range, s")
    ap.add_argument("--push-lead", default="0.2,0.9", help="'before': s before the ball's closest approach")
    ap.add_argument("--push-delay", default="0.1,0.6", help="'after': s after the touch")
    ap.add_argument("--handoff-in", action="store_true",
                    help="walk on the walk policy (seeded cmd_vel, 0.8-1.6 s), then switch to the trap model without stopping")
    ap.add_argument("--handoff-out", action="store_true",
                    help="switch back to the walk model 0.05-0.5 s after the first touch (roll + 6 s if none); a fall "
                         "after it = verdict fell_after_handoff")
    ap.add_argument("--after-handoff", type=float, default=HANDOFF["after"], help="s watched after the switch back")
    ap.add_argument("--plan", action="store_true", help="print the trial plans and exit")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--drive", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    BALL_NOTE[0] = args.ball_note
    LABEL[0] = args.label
    TITLE[0] = args.title
    PUSH.update(mode=args.push, f=parse_range(args.push_f), dur=parse_range(args.push_dur),
                lead=parse_range(args.push_lead), delay=parse_range(args.push_delay))
    HANDOFF.update({"in": args.handoff_in, "out": args.handoff_out, "after": args.after_handoff})
    if args.plan:
        for d in args.drills:
            for n in range(1, args.trials + 1):
                print(json.dumps(with_handoff({**plan_trial(d, n, args.seed), "push": push_plan(d, n, args.seed)},
                                              d, n, args.seed)))
        return 0
    if args.drive:
        if not ros_env_ok():
            if os.environ.get("TRAP_DRILL_REEXEC"):
                raise SystemExit("ROS environment missing even after re-exec")
            reexec_with_ros(argv)
        return drive(args, out)
    workspaces = ba.workspaces_root()
    cout = ba.container_path(out, workspaces)
    out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        cmd = (f"cd {ba.CTR_ROOT} && python3 tools/strategy/trap_drill.py --drive --out {shlex.quote(cout)} "
               f"--trials {args.trials} --drills {args.drills} --seed {args.seed} --model {args.model} "
               f"--robot {args.robot} --watch {args.watch} --push {args.push} --push-f {args.push_f} "
               f"--push-dur {args.push_dur} --push-lead {args.push_lead} --push-delay {args.push_delay}"
               + (" --handoff-in" if args.handoff_in else "") + (" --handoff-out" if args.handoff_out else "")
               + f" --after-handoff {args.after_handoff}")
        subprocess.run([str(ba.SIM), "exec", cmd], check=False)
    trials = load_trials(out)
    (out / "summary.md").write_text(summary_md(trials))
    print((out / "summary.md").read_text())
    if not args.no_render:
        print(f"[trap] {render(trials, args.robot, out, workspaces)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
