#!/usr/bin/env python3
"""Showcase of the zl_robot runtime's policies: one simple scenario each on ONE robot, recorded and captioned.

  docker/sim.sh sim up --role sim --robots robot_05 --headless      # sim (+ relay) and the control stack, no brain
  docker/sim.sh sim up --role control --robots robot_05
  docker/sim.sh sim standup
  python3 tools/strategy/policy_showcase.py                          # all policies of scenarios/policies_1_2_28.yaml
  python3 tools/strategy/policy_showcase.py --only z01_stdpw_down,t4_kicking --out results/policies_1_2_28

Runs on the HOST (docker, ffmpeg). There is no brain: this tool commands the robot itself, through the runtime's own
interfaces (docs/strategy-testing.md, "Showcasing runtime policies"). For each policy of the scenario file it

  1. gets robot_05 standing on the walk policy (tools/standup.py's ready -> reload -> walk if it is not), teleports it
     (and the ball) through /sim/set_robot_pose_05 and /sim/set_ball_pose, runs the scenario's `setup` steps;
  2. starts the sim's state log (/sim/statelog), runs the `steps`: rl_manager/switch_model, cmd_vel, input/intent
     switch_motion, and samples the robot's own reports (state, rl_manager/status active_model, altitude) at 10 Hz;
  3. stops the log, checks the `check` of the scenario against what the robot reported, puts the robot back on the
     walk policy.

Then, on the host, `sim_replay` renders each log from two cameras (a wide 3/4 view and a close-up side view that shows
the posture), ffmpeg draws the captions (policy, what it is, NEW/UPDATED, what is commanded, and the model and state
the robot reports), and the clips are joined with title cards and a summary card.

Output (--out, default results/policies_1_2_28): <policy>.mp4 per policy, compilation.mp4, summary.md, and work/
(state logs, raw renders, <policy>.json with the robot's reports). The folder must be under this repo.

--drive is the part that runs inside the container (ROS); --render-only redoes the videos from an earlier run's work/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import before_after as ba  # noqa: E402
import highlights as hl  # noqa: E402
import side_by_side as sbs  # noqa: E402

DEFAULT_FILE = HERE / "scenarios" / "policies_1_2_28.yaml"
DEFAULT_OUT = ROOT / "results" / "policies_1_2_28"
TAGS = ("NEW", "UPDATED")
STEP_KEYS = {
    "switch": {"model", "note"}, "hold": {"secs", "note"}, "cmd_vel": {"secs", "vx", "vy", "wz", "note"},
    "home": {"secs", "note"}, "motion": {"action", "secs", "vx", "vy", "wz", "note"},
}
HOME_SECS = 3.0   # default length of a `home` step: the walk policy takes over, the robot stands
CHECK_KEYS = {"model_seen", "model_stays", "alt_below", "alt_above", "travelled_at_least", "ball_moved_at_least",
              "ball_dx_at_least", "no_rejected_intents"}
PARK_BALL = (5.0, 3.5)   # where the ball waits when a scenario has none: off to the side, out of every camera
SAMPLE_HZ = 10.0
VERIFIED_ALT = 0.75      # m: standing on the walk policy (IMU altitude at rest is about 0.84)
CLIP_PAD = 0.4           # s of the state log left out at both ends of a render (the log starts/stops asynchronously)
RL_ACTIVE = "rl_active"
RECOVERY = "z01_amp_recovery"   # the runtime's automatic fall recovery model


class ShowcaseError(ValueError):
    pass


# ---- scenario file (pure) -------------------------------------------------------------------------------------------
def _num(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ShowcaseError(f"{where}: want a number, got {v!r}")
    return float(v)


def parse_steps(steps, where: str) -> list[dict]:
    if not isinstance(steps, list) or not steps:
        raise ShowcaseError(f"{where}: want a non-empty list of steps")
    out = []
    for i, s in enumerate(steps):
        w = f"{where}[{i}]"
        if not isinstance(s, dict) or s.get("do") not in STEP_KEYS:
            raise ShowcaseError(f"{w}: want a mapping with do: one of {', '.join(STEP_KEYS)}")
        extra = set(s) - STEP_KEYS[s["do"]] - {"do"}
        if extra:
            raise ShowcaseError(f"{w}: unknown key(s) {', '.join(sorted(extra))} for do: {s['do']}")
        st = {"do": s["do"]}
        if s["do"] == "switch":
            if not isinstance(s.get("model"), str) or not s["model"]:
                raise ShowcaseError(f"{w}: switch needs model: <name>")
            st["model"] = s["model"]
        if s["do"] == "motion":
            if not isinstance(s.get("action"), str) or not s["action"]:
                raise ShowcaseError(f"{w}: motion needs action: <selector>")
            st["action"] = s["action"]
        if "note" in s:
            if not isinstance(s["note"], str) or not s["note"].strip():
                raise ShowcaseError(f"{w}.note: want text")
            st["note"] = s["note"].strip()
        if s["do"] == "home":
            s = dict(s, secs=s.get("secs", HOME_SECS))
        if s["do"] in ("hold", "cmd_vel", "motion", "home"):
            if "secs" not in s:
                raise ShowcaseError(f"{w}: {s['do']} needs secs")
            st["secs"] = _num(s["secs"], f"{w}.secs")
            if not 0 < st["secs"] <= 60:
                raise ShowcaseError(f"{w}.secs: want 0 < secs <= 60")
        if s["do"] in ("cmd_vel", "motion"):
            for k in ("vx", "vy", "wz"):
                st[k] = _num(s.get(k, 0.0), f"{w}.{k}")
        out.append(st)
    return out


def parse_policy(p, i: int) -> dict:
    where = f"policies[{i}]"
    if not isinstance(p, dict):
        raise ShowcaseError(f"{where}: want a mapping")
    for k in ("name", "tag", "alias", "alias_en", "what", "robot_pose", "steps"):
        if k not in p:
            raise ShowcaseError(f"{where}: missing {k}")
    name = p["name"]
    if not isinstance(name, str) or not name.replace("_", "").isalnum():
        raise ShowcaseError(f"{where}.name: want a model name, got {name!r}")
    where = f"policy {name}"
    if p["tag"] not in TAGS:
        raise ShowcaseError(f"{where}.tag: want one of {', '.join(TAGS)}")
    for k in ("alias", "alias_en", "what"):
        if not isinstance(p[k], str) or not p[k].strip():
            raise ShowcaseError(f"{where}.{k}: want text")
    pose = p["robot_pose"]
    if not isinstance(pose, list) or len(pose) != 3:
        raise ShowcaseError(f"{where}.robot_pose: want [x, y, theta]")
    out = {"name": name, "tag": p["tag"], "alias": p["alias"].strip(), "alias_en": p["alias_en"].strip(),
           "what": " ".join(p["what"].split()), "robot_pose": [_num(v, f"{where}.robot_pose") for v in pose],
           "steps": parse_steps(p["steps"], f"{where}.steps"),
           "setup": parse_steps(p["setup"], f"{where}.setup") if p.get("setup") else []}
    ball = p.get("ball")
    if ball is not None:
        if not isinstance(ball, list) or len(ball) != 2:
            raise ShowcaseError(f"{where}.ball: want [x, y]")
        out["ball"] = [_num(v, f"{where}.ball") for v in ball]
    else:
        out["ball"] = None
    chk = p.get("check") or {}
    if not isinstance(chk, dict) or set(chk) - CHECK_KEYS:
        raise ShowcaseError(f"{where}.check: keys must be among {', '.join(sorted(CHECK_KEYS))}")
    out["check"] = dict(chk)
    return out


def parse_doc(doc) -> dict:
    if not isinstance(doc, dict) or not isinstance(doc.get("policies"), list) or not doc["policies"]:
        raise ShowcaseError("want a mapping with a non-empty `policies` list")
    robot = doc.get("robot", "robot_05")
    if not isinstance(robot, str) or not robot.startswith("robot_0") or len(robot) != 8:
        raise ShowcaseError(f"robot: want robot_01 .. robot_06, got {robot!r}")
    home = doc.get("home_model", "z01_pa_walk")
    if not isinstance(home, str) or not home:
        raise ShowcaseError("home_model: want a model name")
    pols = [parse_policy(p, i) for i, p in enumerate(doc["policies"])]
    names = [p["name"] for p in pols]
    if len(set(names)) != len(names):
        raise ShowcaseError("duplicate policy names")
    return {"description": str(doc.get("description", "")).strip(), "runtime": str(doc.get("runtime", "")).strip(), "robot": robot, "home_model": home,
            "policies": pols}


def load_policies(path) -> dict:
    import yaml
    path = Path(path)
    try:
        doc = yaml.safe_load(path.read_text())
    except OSError as e:
        raise ShowcaseError(f"{path}: cannot read: {e}") from None
    except yaml.YAMLError as e:
        raise ShowcaseError(f"{path}: not valid YAML: {e}") from None
    try:
        return parse_doc(doc)
    except ShowcaseError as e:
        raise ShowcaseError(f"{path}: {e}") from None


def select(doc: dict, only: str | None) -> list[dict]:
    if not only:
        return doc["policies"]
    want = [n.strip() for n in only.split(",") if n.strip()]
    have = {p["name"]: p for p in doc["policies"]}
    bad = [n for n in want if n not in have]
    if bad:
        raise ShowcaseError(f"unknown policy {', '.join(bad)}; have: {', '.join(have)}")
    return [have[n] for n in want]


# ---- texts (pure) ---------------------------------------------------------------------------------------------------
def step_text(step: dict) -> str:
    """What one step commands, in a few words (the caption's step line)."""
    d = step["do"]
    if step.get("note"):
        return step["note"]
    if d == "switch":
        return f"switch_model {step['model']}"
    if d == "home":
        return "switch_model back to the walk policy"
    if d == "hold":
        return f"hold, no command ({step['secs']:g} s)"
    vel = ", ".join(f"{n} {step[k]:g}" for n, k in (("vx", "vx"), ("vy", "vy"), ("wz", "wz")) if step.get(k))
    if d == "cmd_vel":
        return f"cmd_vel {vel or 'zero'} ({step['secs']:g} s)"
    return f"input/intent switch_motion {step['action']}" + (f" + cmd_vel {vel}" if vel else "") + f" ({step['secs']:g} s)"


def commanded_text(policy: dict) -> str:
    return "; ".join(step_text(s) for s in policy["steps"] if s["do"] != "home" or len(policy["steps"]) == 1)


def title_text(policy: dict) -> str:
    return f"{policy['name']}  [{policy['tag']}]"


def subtitle_text(policy: dict) -> str:
    return policy["alias_en"]


def status_text(model: str, state: str) -> str:
    return f"rl_manager active_model: {model or '-'}   state: {state or '-'}"


def segments(rows: list[tuple[float, str]], end: float) -> list[tuple[float, float, str]]:
    """[(clip time, value)] -> [(t0, t1, value)] of constant stretches, the last one running to `end`."""
    out: list[tuple[float, float, str]] = []
    for t, v in rows:
        if out and out[-1][2] == v:
            continue
        if out:
            out[-1] = (out[-1][0], t, out[-1][2])
        out.append((t, end, v))
    return out


def fmt_yaml_num(v) -> str:
    return f"{v:g}"


# ---- checks (pure) --------------------------------------------------------------------------------------------------
def evaluate(check: dict, tl: list[dict], steps_ev: list[dict]) -> list[dict]:
    """Judge a run against its `check`. tl: the 10 Hz timeline of the recorded steps ({t, model, state, alt, pose,
    ball}), steps_ev: the step log ({do, model, ok, msg, rejected}). Returns [{check, ok, detail}]."""
    out = []

    def add(name, ok, detail):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    alts = [r["alt"] for r in tl if r.get("alt") is not None]
    if "model_seen" in check:
        m = check["model_seen"]
        seen = [r["t"] for r in tl if r.get("model") == m]
        add("model_seen", seen, f"rl_manager reported active_model={m} from t={seen[0]:.1f} s" if seen
            else f"rl_manager never reported active_model={m}")
    if "model_stays" in check:
        m = check["model_stays"]
        first = next((i for i, r in enumerate(tl) if r.get("model") == m), None)
        if first is None:
            add("model_stays", False, f"{m} was never active")
        else:
            # while the robot is meant to be on the model: until the scenario sends it home
            end = next((r["t"] for r in tl if r.get("home")), tl[-1]["t"])
            left = [r for r in tl[first:] if r["t"] < end and r.get("model") != m]
            add("model_stays", not left, f"{m} stayed active until t={end:.1f} s" if not left else
                f"the active model changed to {left[0].get('model')} at t={left[0]['t']:.1f} s (fell, recovery took over?)")
    if "alt_below" in check:
        lo = min(alts) if alts else None
        add("alt_below", lo is not None and lo < check["alt_below"],
            f"lowest altitude {lo:.2f} m (want < {check['alt_below']:g})" if lo is not None else "no altitude samples")
    if "alt_above" in check:
        # the altitude just before the scenario sends the robot home
        end = next((r["t"] for r in tl if r.get("home")), tl[-1]["t"] + 1.0)
        last = [r["alt"] for r in tl if r["t"] < end and r.get("alt") is not None][-5:]
        v = sum(last) / len(last) if last else None
        add("alt_above", v is not None and v > check["alt_above"],
            f"altitude {v:.2f} m at the end of the policy phase (want > {check['alt_above']:g})" if v is not None
            else "no altitude samples")
    if "travelled_at_least" in check:
        pts = [r["pose"] for r in tl if r.get("pose")]
        d = max((math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]) for p in pts), default=0.0)
        add("travelled_at_least", d >= check["travelled_at_least"],
            f"moved {d:.2f} m from the start (want >= {check['travelled_at_least']:g})")
    if check.get("ball_moved_at_least") is not None or check.get("ball_dx_at_least") is not None:
        pts = [r["ball"] for r in tl if r.get("ball")]
        b0 = pts[0] if pts else None
        far = max(pts, key=lambda p: math.hypot(p[0] - b0[0], p[1] - b0[1])) if pts else None
        moved = math.hypot(far[0] - b0[0], far[1] - b0[1]) if pts else 0.0
        dx = far[0] - b0[0] if pts else 0.0
        if "ball_moved_at_least" in check:
            add("ball_moved_at_least", moved >= check["ball_moved_at_least"],
                f"the ball moved {moved:.2f} m (want >= {check['ball_moved_at_least']:g})")
        if "ball_dx_at_least" in check:
            add("ball_dx_at_least", dx >= check["ball_dx_at_least"],
                f"the ball moved {dx:+.2f} m along +x, towards the +x goal (want >= {check['ball_dx_at_least']:g})")
    if check.get("no_rejected_intents"):
        rej = sum(e.get("rejected", 0) for e in steps_ev)
        acc = [e for e in steps_ev if e["do"] == "motion"]
        add("no_rejected_intents", rej == 0, f"{len(acc)} switch_motion intents sent, {rej} rejected_intent messages")
    for e in steps_ev:
        if e["do"] in ("switch", "home") and e.get("ok") is False:
            add("switch_accepted", False, f"switch_model {e.get('model')} refused: {e.get('msg')}")
    return out


def run_ok(checks: list[dict]) -> bool:
    return bool(checks) and all(c["ok"] for c in checks)


def short_note(r: dict) -> str:
    """One line for the summary card: the first failed check, else the last check (the outcome)."""
    checks = r.get("checks") or []
    bad = [c for c in checks if not c["ok"]]
    pick = (bad or checks[-1:] or [{"detail": r.get("note", "")}])[0]
    return pick["detail"]


def table_rows(results: list[dict]) -> list[list[str]]:
    rows = []
    for r in results:
        p = r["policy"]
        ok = "yes" if r["ok"] else "NO"
        rows.append([p["name"], p["tag"], ok, short_note(r)])
    return rows


def card_table_lines(results: list[dict]) -> list[tuple[str, int, str]]:
    """The end card: a monospace table, one policy per line."""
    w = max([len(r["policy"]["name"]) for r in results] + [6])
    lines = [("Summary: runtime 1.2.28 policies on one robot", 40, "white"), ("", 20, "white"),
             (f"{'policy':<{w}}  {'tag':<8}  {'ran OK':<6}  notes", 26, "0x9fd3ff")]
    for name, tag, ok, note in table_rows(results):
        lines.append((f"{name:<{w}}  {tag:<8}  {ok:<6}  {textwrap.shorten(note, 70, placeholder='...')}", 26,
                      "0x7ee787" if ok == "yes" else "0xff7b72"))
    return lines


def title_card_lines(policies: list[dict], runtime: str) -> list[tuple[str, int, str]]:
    lines = [(f"zl_robot {runtime}: new and updated policies", 46, "white"),
             ("one robot in the sim, one simple scenario each", 28, "0x9fd3ff"), ("", 20, "white")]
    for tag, colour in (("NEW", "0x7ee787"), ("UPDATED", "0xffd866")):
        mine = [p for p in policies if p["tag"] == tag]
        if mine:
            lines.append((f"{tag}", 32, colour))
            lines += [(f"   {p['name']}   {p['alias_en']}", 28, "white") for p in mine]
    return lines


def intro_card_lines(policy: dict) -> list[tuple[str, int, str]]:
    colour = "0x7ee787" if policy["tag"] == "NEW" else "0xffd866"
    lines = [(policy["name"], 50, "white"), (policy["tag"], 36, colour), (policy["alias_en"], 32, "0x9fd3ff"), ("", 20, "white")]
    lines += [(ln, 26, "white") for ln in textwrap.wrap(policy["what"], 72)]
    return lines


def summary_md(results: list[dict], doc: dict, runtime: str) -> str:
    out = [f"# zl_robot {runtime}: new and updated policies on one robot", "",
           f"Robot {doc['robot']} (team B), no brain; the showcase tool places it, stands it up on `{doc['home_model']}`, "
           "switches the policy through `rl_manager/switch_model` and commands it for a few seconds. "
           "\"Ran OK\" is judged on what the robot itself reported (rl_manager/status active_model, state, IMU altitude) "
           "and the ball/robot ground truth, not on the video.", "",
           "| policy | tag | alias | ran OK | evidence |", "|---|---|---|---|---|"]
    for r in results:
        p = r["policy"]
        out.append(f"| `{p['name']}` | {p['tag']} | {p['alias']} ({p['alias_en']}) | {'yes' if r['ok'] else '**NO**'} | "
                   f"{r['note']} |")
    out.append("")
    for r in results:
        p = r["policy"]
        out += [f"## {p['name']} ({p['tag']}): {p['alias']} = {p['alias_en']}", "", p["what"], "",
                f"Commanded: {commanded_text(p)}.", ""]
        out += [f"- {'ok' if c['ok'] else 'FAILED'}: {c['detail']}" for c in r["checks"]]
        if r.get("clip"):
            out.append(f"- clip: `{r['clip']}`")
        out.append("")
    return "\n".join(out)


# ---- driving the robot (inside the container, ROS) -------------------------------------------------------------------
def ros_env_ok() -> bool:
    try:
        import rclpy  # noqa: F401
        return os.environ.get("ROS_DOMAIN_ID") == "10"
    except ImportError:
        return False


def reexec_with_ros(argv: list[str]) -> None:
    import scenario
    cmd = scenario.run_env(10) + "exec python3 " + " ".join(shlex.quote(a) for a in [str(Path(__file__).resolve())] + argv)
    os.execvpe("bash", ["bash", "-c", cmd], {**os.environ, "SHOWCASE_REEXEC": "1"})


class Rig:
    """The ROS side: the robot's reports, the sim's teleport topics, switch_model, cmd_vel, intents, the state log."""

    def __init__(self, robot: str):
        import rclpy
        from geometry_msgs.msg import Point, Pose2D, Twist, Vector3
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from robot_interfaces.msg import RlManagerStatus, RobotIntent, RobotState
        from robot_interfaces.srv import SwitchRlModel
        from std_msgs.msg import String
        from yesense_interface.msg import NavAll
        self.rclpy, self.robot = rclpy, robot
        self.M = types_ns(Point=Point, Pose2D=Pose2D, Twist=Twist, Vector3=Vector3, RobotIntent=RobotIntent,
                          SwitchRlModel=SwitchRlModel, String=String)
        self.node = Node("policy_showcase")
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        n, r = self.node, robot
        self.st = {"state": "", "model": "", "alt": None, "pose": None, "ball": None, "ready": None, "err": ""}
        self.rejected = 0
        n.create_subscription(RobotState, f"/{r}/state", self._on_state, be)
        n.create_subscription(RlManagerStatus, f"/{r}/rl_manager/status", self._on_rl, be)
        n.create_subscription(NavAll, f"/{r}/imu/nav_all", lambda m: self.st.__setitem__("alt", float(m.pos.altitude)), be)
        n.create_subscription(Pose2D, f"/soccer/ground_truth_pose/{r}",
                              lambda m: self.st.__setitem__("pose", (m.x, m.y, m.theta)), 10)
        n.create_subscription(Point, "/sim/ball_pose", lambda m: self.st.__setitem__("ball", (m.x, m.y)), 10)
        n.create_subscription(RobotIntent, f"/{r}/router/rejected_intent", self._on_rejected, 10)
        self.pub_pose = n.create_publisher(Pose2D, f"/sim/set_robot_pose_{r.rsplit('_', 1)[1]}", rel)
        self.pub_ball = n.create_publisher(Point, "/sim/set_ball_pose", rel)
        self.pub_twist = n.create_publisher(Vector3, "/sim/set_ball_twist", rel)
        self.pub_vel = n.create_publisher(Twist, f"/{r}/cmd_vel", 10)
        self.pub_intent = n.create_publisher(RobotIntent, f"/{r}/input/intent", rel)
        self.pub_log = n.create_publisher(String, "/sim/statelog", rel)
        self.switch_cli = n.create_client(SwitchRlModel, f"/{r}/rl_manager/switch_model")

    def _on_state(self, m):
        self.st["state"] = str(m.state_name)

    def _on_rl(self, m):
        self.st["model"], self.st["ready"], self.st["err"] = str(m.active_model), bool(m.model_ready), str(m.error_message)

    def _on_rejected(self, m):
        if m.command == "switch_motion":
            self.rejected += 1

    def spin(self, sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait_for(self, cond, timeout: float, what: str) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.spin(0.05)
            if cond():
                return
        raise ShowcaseError(f"timeout ({timeout:g} s): {what}; last report {self.st}")

    def switch_model(self, name: str) -> tuple[bool, str]:
        if not self.switch_cli.wait_for_service(timeout_sec=5.0):
            return False, "rl_manager/switch_model not available"
        req = self.M.SwitchRlModel.Request()
        req.model_name = name
        fut = self.switch_cli.call_async(req)
        end = time.monotonic() + 8.0
        while not fut.done() and time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        if not fut.done():
            return False, "switch_model timed out"
        return bool(fut.result().success), str(fut.result().message)

    def send_intent(self, itype: str, command: str, action: str) -> None:
        m = self.M.RobotIntent()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.source, m.intent_type, m.command, m.action, m.priority = "api", itype, command, action, 60
        for _ in range(3):
            self.pub_intent.publish(m)
            self.spin(0.05)

    def cmd_vel(self, vx: float, vy: float, wz: float) -> None:
        t = self.M.Twist()
        t.linear.x, t.linear.y, t.angular.z = vx, vy, wz
        self.pub_vel.publish(t)

    def standing(self, home: str) -> bool:
        s = self.st
        return s["state"] == RL_ACTIVE and s["model"] == home and (s["alt"] or 0.0) >= VERIFIED_ALT

    def ensure_standing(self, home: str, timeout: float = 60.0) -> None:
        """Robot standing on the walk policy: switch back if another policy is active, run tools/standup.py's
        ready -> reload -> walk when the robot is not up at all."""
        sys.path.insert(0, str(ROOT / "tools"))
        import standup
        end = time.monotonic() + timeout
        last_switch = 0.0
        stable = 0
        while time.monotonic() < end:
            self.spin(0.2)
            stable = stable + 1 if self.standing(home) else 0
            if stable >= 5:
                return
            if self.st["state"] != RL_ACTIVE:   # not up (lying, damped, ...): the standup path of `robocup_sim standup`
                sn = standup.Standup([self.robot], 0.5, 40.0)
                while sn.tick():
                    self.rclpy.spin_once(sn, timeout_sec=0.2)
                    time.sleep(0.1)
                sn.destroy_node()
            elif self.st["model"] not in (home, RECOVERY) and time.monotonic() - last_switch > 3.0:
                self.switch_model(home)   # another policy is active; the fall recovery is left to finish
                last_switch = time.monotonic()
        raise ShowcaseError(f"{self.robot} did not get standing on {home} within {timeout:g} s; last report {self.st}")

    def place(self, pose: list[float], ball: tuple[float, float], timeout: float = 10.0) -> None:
        """Teleport the robot and the ball, until the ground truth says they are there."""
        end = time.monotonic() + timeout
        P = self.M
        while time.monotonic() < end:
            self.pub_pose.publish(P.Pose2D(x=pose[0], y=pose[1], theta=pose[2]))
            self.pub_ball.publish(P.Point(x=ball[0], y=ball[1], z=0.11))
            self.pub_twist.publish(P.Vector3(x=0.0, y=0.0, z=0.0))
            self.spin(0.15)
            p, b = self.st["pose"], self.st["ball"]
            if p and b and math.hypot(p[0] - pose[0], p[1] - pose[1]) < 0.15 and math.hypot(b[0] - ball[0], b[1] - ball[1]) < 0.15:
                return
        raise ShowcaseError(f"teleport not verified within {timeout:g} s (robot {self.st['pose']}, ball {self.st['ball']})")

    def statelog(self, cmd: str, path: str | None = None) -> None:
        end = time.monotonic() + 10.0
        while self.pub_log.get_subscription_count() == 0 and time.monotonic() < end:
            self.spin(0.1)
        self.pub_log.publish(self.M.String(data=f"{cmd} {path}" if path else cmd))
        self.spin(0.5)

    def sample(self) -> dict:
        s = self.st
        return {"wall": time.time(), "state": s["state"], "model": s["model"], "alt": s["alt"], "pose": s["pose"],
                "ball": s["ball"], "ready": s["ready"]}


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def run_steps(rig: Rig, steps: list[dict], home: str, record: bool, t_ref: float, tl: list[dict], ev: list[dict]) -> None:
    """Run steps; when `record`, sample the robot's reports at 10 Hz into tl (t = seconds since t_ref) and log the steps."""
    for i, s in enumerate(steps):
        d = s["do"]
        e = {"i": i, "do": d, "text": step_text(s), "wall0": time.time(), "model": s.get("model"), "rejected": 0}
        rej0 = rig.rejected
        secs = s.get("secs", 0.0)
        if d in ("switch", "home"):
            target = s["model"] if d == "switch" else home
            e["model"] = target
            e["ok"], e["msg"] = rig.switch_model(target)
            secs = secs if d == "home" else 0.5   # let the switch show in the reports
        elif d == "motion":
            rig.send_intent("motion", "switch_motion", s["action"])
        t_end = time.monotonic() + secs
        k = 0
        while time.monotonic() < t_end or k == 0:
            if d in ("cmd_vel", "motion"):
                rig.cmd_vel(s["vx"], s["vy"], s["wz"])
            rig.spin(1.0 / SAMPLE_HZ)
            k += 1
            if record:
                row = rig.sample()
                row.update(t=row["wall"] - t_ref, step=i, home=(d == "home"))
                tl.append(row)
        if d in ("cmd_vel", "motion"):
            rig.cmd_vel(0.0, 0.0, 0.0)
        e["wall1"] = time.time()
        e["rejected"] = rig.rejected - rej0
        if record:
            ev.append(e)


def drive_policy(rig: Rig, pol: dict, home: str, work: Path) -> dict:
    """One policy end to end (see the module docstring). Returns the result dict that is written to <name>.json."""
    name = pol["name"]
    state_dir = work / f"{name}.state"
    print(f"[showcase] {name}: standing up, placing", flush=True)
    rig.ensure_standing(home)
    ball = tuple(pol["ball"]) if pol["ball"] else PARK_BALL
    rig.place(pol["robot_pose"], ball)
    rig.spin(1.0)
    rig.ensure_standing(home, 30.0)
    if pol["setup"]:
        print(f"[showcase] {name}: setup (not recorded)", flush=True)
        run_steps(rig, pol["setup"], home, False, 0.0, [], [])
    # the state log: wait until state.bin really has records
    rig.statelog("stop")
    for attempt in (1, 2):
        rig.statelog("start", str(state_dir))
        end = time.monotonic() + 6.0
        while time.monotonic() < end and not ((state_dir / "state.bin").exists() and (state_dir / "state.bin").stat().st_size > 12):
            rig.spin(0.2)
        if (state_dir / "state.bin").exists() and (state_dir / "state.bin").stat().st_size > 12:
            break
        if attempt == 2:
            raise ShowcaseError(f"the sim did not start the state log in {state_dir}")
    t_ref = time.time()
    rig.spin(0.5)
    print(f"[showcase] {name}: recording: {commanded_text(pol)}", flush=True)
    tl, ev = [], []
    rig.rejected = 0
    run_steps(rig, pol["steps"], home, True, t_ref, tl, ev)
    rig.spin(0.5)
    rig.statelog("stop")
    final = rig.sample()
    checks = evaluate(pol["check"], tl, ev)
    ok = run_ok(checks)
    note = "; ".join(c["detail"] for c in checks)
    print(f"[showcase] {name}: {'OK' if ok else 'NOT OK'}: {note}", flush=True)
    res = {"name": name, "ok": ok, "note": note, "checks": checks, "steps": ev, "timeline": tl, "t_ref": t_ref,
           "final": {k: final[k] for k in ("state", "model", "alt")}, "state_dir": f"{name}.state"}
    (work / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def drive(doc: dict, pols: list[dict], out: Path) -> int:
    import rclpy
    rclpy.init()
    rig = Rig(doc["robot"])
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    rc = 0
    try:
        rig.wait_for(lambda: rig.st["state"] and rig.st["model"] and rig.st["alt"] is not None
                     and rig.st["pose"] is not None and rig.st["ball"] is not None, 30.0,
                     "no state / rl_manager status / IMU / ground truth: is the sim up with control (and the relay)?")
        for pol in pols:
            try:
                res = drive_policy(rig, pol, doc["home_model"], work)
                rc |= 0 if res["ok"] else 1
            except ShowcaseError as e:
                print(f"[showcase] {pol['name']}: ERROR {e}", flush=True)
                (work / f"{pol['name']}.json").write_text(json.dumps(
                    {"name": pol["name"], "ok": False, "error": str(e), "note": f"ERROR: {e}", "checks": [],
                     "steps": [], "timeline": []}, indent=1) + "\n")
                rig.statelog("stop")
                rc = 1
        try:
            rig.ensure_standing(doc["home_model"], 40.0)
        except ShowcaseError as e:
            print(f"[showcase] WARNING: {e}", flush=True)
    finally:
        rig.statelog("stop")
        rig.node.destroy_node()
        rclpy.shutdown()
    return rc


# ---- rendering (host) -----------------------------------------------------------------------------------------------
CAMERAS = (
    ("wide 3/4 view", {"type": "track", "body": None, "distance": 5.0, "azimuth": 135.0, "elevation": -22.0}),
    ("close-up, side view", {"type": "track", "body": None, "distance": 2.6, "azimuth": 90.0, "elevation": -4.0}),
)


def camera_shots(robot: str, t0: float, t1: float) -> list[dict]:
    shots = []
    for _, cam in CAMERAS:
        shots.append({"t0": round(t0, 3), "t1": round(t1, 3), "speed": 1.0, "camera": dict(cam, body=robot)})
    return shots


def caption_clip(src: Path, start: float, dur: float, out: Path, pol: dict, angle: str, status_segs, step_segs,
                 tmp: Path) -> None:
    """Cut [start, start+dur) of src and draw the captions: title and what it is (top), the commanded step and the
    status the robot reports (bottom, changing with the run), the camera name."""
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    k = out.stem
    txt = lambda name, text: hl.textfile(tmp, f"{k}.{name}", text)
    parts = [
        f"drawtext={f}textfile='{txt('title', title_text(pol))}':x=14:y=14:fontsize=34:{hl.BOX}:expansion=none",
        f"drawtext={f}textfile='{txt('sub', subtitle_text(pol))}':x=14:y=70:fontsize=26:{hl.BOX}:expansion=none",
        f"drawtext={f}textfile='{txt('angle', angle)}':x=w-text_w-14:y=14:fontsize=26:{hl.BOX}:expansion=none",
    ]
    for j, (a, b, text) in enumerate(step_segs):
        parts.append(f"drawtext={f}textfile='{txt(f'step{j}', 'commanded: ' + text)}':x=(w-text_w)/2:y=h-96:fontsize=28:"
                     f"{hl.BOX}:expansion=none:enable='gte(t,{a:.3f})*lt(t,{b:.3f})'")
    for j, (a, b, text) in enumerate(status_segs):
        parts.append(f"drawtext={f}textfile='{txt(f'stat{j}', text)}':x=(w-text_w)/2:y=h-text_h-14:fontsize=26:"
                     f"fontcolor=0xffe28a:box=1:boxcolor=black@0.6:boxborderw=8:expansion=none:"
                     f"enable='gte(t,{a:.3f})*lt(t,{b:.3f})'")
    hl.ffmpeg("-ss", f"{start:.4f}", "-t", f"{dur:.4f}", "-i", str(src), "-vf", ",".join(parts), *hl.ENC, str(out))


def clip_segments(pol: dict, res: dict, sl, t_clip0: float, dur: float):
    """Status / step stretches in clip time, from the 10 Hz timeline: the robot's wall stamps -> sim time through the
    state log -> seconds from the start of the rendered window (sim time t_clip0)."""
    def clip_t(wall: float) -> float:
        return sl.sim_of_wall(wall) - t_clip0
    stat = [(max(0.0, clip_t(r["wall"])), status_text(r["model"], r["state"])) for r in res["timeline"]]
    stat = [(t, v) for t, v in stat if t < dur]
    steps = [(max(0.0, clip_t(e["wall0"])), step_text(pol["steps"][e["i"]])) for e in res["steps"]]
    steps = [(t, v) for t, v in steps if t < dur]
    if stat and stat[0][0] > 0:
        stat.insert(0, (0.0, stat[0][1]))
    return segments(stat, dur), segments(steps, dur)


def render_policy(doc: dict, pol: dict, res: dict, out: Path, workspaces: Path, tmp: Path) -> Path | None:
    name = pol["name"]
    work = out / "work"
    state = work / f"{name}.state"
    if "error" in res or not (state / "state.bin").exists():
        return None
    sl = hl.StateLog(state)
    t0, t1 = sl.first + CLIP_PAD, sl.last - CLIP_PAD
    if t1 - t0 < 2.0:
        print(f"[showcase] {name}: state log too short ({sl.last - sl.first:.1f} s), not rendered", flush=True)
        return None
    shots = camera_shots(doc["robot"], t0, t1)
    shots_file = work / f"{name}.shots.json"
    shots_file.write_text(json.dumps(shots, indent=1))
    raw = work / f"{name}.raw.mp4"
    print(f"[showcase] {name}: rendering {len(shots)} camera shots of {t1 - t0:.1f} s", flush=True)
    hl.sim_replay(hl.container_state_dir(work / name, workspaces), shots_file, raw, workspaces)
    segs = []
    pos = 0
    for (angle, _), shot in zip(CAMERAS, shots):
        frames = hl.replay_frames(shot["t0"], shot["t1"], shot["speed"])
        stat, steps = clip_segments(pol, res, sl, shot["t0"], frames / hl.FPS)
        seg = work / f"{name}_{angle.split(',')[0].split()[0]}.mp4"
        caption_clip(raw, max(0.0, (pos - 0.5) / hl.FPS), frames / hl.FPS, seg, pol, angle, stat, steps, tmp)
        segs.append(seg)
        pos += frames
    clip = out / f"{name}.mp4"
    hl.concat(segs, clip)
    return clip


def render(doc: dict, pols: list[dict], out: Path, workspaces: Path, runtime: str) -> list[dict]:
    results = []
    work = out / "work"
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for pol in pols:
            jf = work / f"{pol['name']}.json"
            if not jf.exists():
                raise SystemExit(f"{jf} missing: run the scenarios first (without --render-only)")
            res = json.loads(jf.read_text())
            clip = render_policy(doc, pol, res, out, workspaces, tmp)
            results.append({"policy": pol, "ok": bool(res.get("ok")), "note": res.get("note", ""),
                            "checks": res.get("checks", []), "clip": f"{pol['name']}.mp4" if clip else None,
                            "clip_path": clip, "final": res.get("final")})
        # compilation: title card, per clip an intro card + the clip, summary card
        parts = []
        card = tmp / "title.png"
        hl.card_png(title_card_lines([r["policy"] for r in results], runtime), card, tmp)
        parts_file = work / "title.mp4"
        hl.card_clip(card, 4.0, parts_file)
        parts.append(parts_file)
        for r in results:
            if not r["clip_path"]:
                continue
            png = tmp / f"intro_{r['policy']['name']}.png"
            hl.card_png(intro_card_lines(r["policy"]), png, tmp)
            mp4 = work / f"intro_{r['policy']['name']}.mp4"
            hl.card_clip(png, 2.5, mp4)
            parts += [mp4, r["clip_path"]]
        png = tmp / "summary.png"
        hl.card_png(card_table_lines(results), png, tmp, mono=True)
        mp4 = work / "summary.mp4"
        hl.card_clip(png, 7.0, mp4)
        parts.append(mp4)
        hl.concat(parts, out / "compilation.mp4")
    (out / "summary.md").write_text(summary_md(results, doc, runtime))
    return results


# ---- main -----------------------------------------------------------------------------------------------------------
def run_drive_in_container(file: Path, only: str | None, out: Path, workspaces: Path) -> int:
    cmd = (f"cd {ba.CTR_ROOT} && python3 tools/strategy/policy_showcase.py {shlex.quote(ba.container_path(file, workspaces))} "
           f"--drive --out {shlex.quote(ba.container_path(out, workspaces))}" + (f" --only {shlex.quote(only)}" if only else ""))
    return subprocess.run([str(ba.SIM), "exec", cmd]).returncode


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", nargs="?", default=str(DEFAULT_FILE), help="scenario file (default scenarios/policies_1_2_28.yaml)")
    ap.add_argument("--only", default=None, help="comma-separated policy names (default all)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output folder, under this repo")
    ap.add_argument("--list", action="store_true", help="list the policies and what each scenario commands")
    ap.add_argument("--render-only", action="store_true", help="only render the videos from an earlier run's work/")
    ap.add_argument("--no-render", action="store_true", help="only run the scenarios, no videos")
    ap.add_argument("--drive", action="store_true", help=argparse.SUPPRESS)   # the container side
    args = ap.parse_args(argv)
    try:
        doc = load_policies(args.file)
        pols = select(doc, args.only)
    except ShowcaseError as e:
        raise SystemExit(f"scenario file error: {e}")
    if args.list:
        for p in pols:
            print(f"{p['name']:<28} {p['tag']:<8} {p['alias_en']}: {commanded_text(p)}")
        return 0
    out = Path(args.out).resolve()
    if args.drive:
        if not ros_env_ok():
            if os.environ.get("SHOWCASE_REEXEC"):
                raise SystemExit("ROS environment missing even after re-exec")
            reexec_with_ros(argv)
        return drive(doc, pols, out)
    workspaces = ba.workspaces_root()
    ba.container_path(out, workspaces)   # must be visible in the container
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    if not args.render_only:
        rc = run_drive_in_container(Path(args.file).resolve(), args.only, out, workspaces)
    if not args.no_render:
        results = render(doc, pols, out, workspaces, doc["runtime"] or "runtime")
        print((out / "summary.md").read_text())
        print(f"[showcase] {out / 'compilation.mp4'}")
        rc = rc or (0 if all(r["ok"] for r in results) else 1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
