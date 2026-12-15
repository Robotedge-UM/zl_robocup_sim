#!/usr/bin/env python3
"""Keeper reel: strikers' shots at the keeper's goal, and the keeper pushed while it traps, in one video.

Two steps, against a running runtime/keeper_match.sh (keeper = robot_01, team A, defends the +x goal in the world frame):

  record  (in the container, ROS 2 env; docker/sim.sh exec):
      python3 tools/strategy/keeper_push_reel.py record --out results/keeper_reel/<run> --minutes 12 --power 150
    starts the sim's state log, and for --minutes:
      * each time the keeper's rl_manager switches to the trap policy (z01_trap) it is shoved once, --delay s later
        (random in the range) if it is still trapping: --power N for --dur s in a random horizontal direction through
        /sim/push_robot_01 (the same push as F8 in the viewer);
      * shots: the ball leaving a striker (robot_05 / robot_06 within 1 m) at >= 2 m/s on a path that crosses the
        keeper's goal line inside the posts (+-1.6 m) within 4 s;
      * 20 Hz samples of the ball, the keeper (ground truth pose, IMU altitude) and its active model.
    Everything goes to <out>/events.jsonl, the state log to <out>/state/.

  render  (on the host):
      python3 tools/strategy/keeper_push_reel.py render --out results/keeper_reel/<run>
    grades every event (shot: GOAL / saved or blocked / wide; push: stayed up or FELL, from the IMU altitude), cuts a
    clip around each (merging overlaps), renders them with sim_replay from a camera behind and above the keeper's
    shoulder, captions them, and writes <out>/keeper_reel.mp4 with a title card and a results card.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

GOAL_X, POST_Y = 11.02, 1.3          # large pitch, world frame: the keeper (team A) defends +x
KEEPER, STRIKERS = "robot_01", ("robot_05", "robot_06")
TRAP_MODEL = "z01_trap"
FALL_ALT = 0.45                      # m: IMU altitude below this = on the ground
SAMPLE_DT = 0.05


# ---- record (container) -------------------------------------------------------------------------------------------
def record(a) -> None:
    import rclpy
    from geometry_msgs.msg import Point, Pose2D, Vector3
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from robot_interfaces.msg import RlManagerStatus
    from std_msgs.msg import String
    from yesense_interface.msg import NavAll

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ev_f = open(out / "events.jsonl", "a")

    def emit(kind: str, **kw) -> None:
        ev_f.write(json.dumps({"kind": kind, "wall": round(time.time(), 3), **kw}) + "\n")
        ev_f.flush()

    rclpy.init()
    n = Node("keeper_push_reel")
    rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    st = {"ball": None, "model": "", "alt": None, "pose": {}}
    n.create_subscription(Point, "/sim/ball_pose", lambda m: st.__setitem__("ball", (m.x, m.y, m.z)), be)
    n.create_subscription(RlManagerStatus, f"/{KEEPER}/rl_manager/status",
                          lambda m: st.__setitem__("model", str(m.active_model)), be)
    n.create_subscription(NavAll, f"/{KEEPER}/imu/nav_all", lambda m: st.__setitem__("alt", float(m.pos.altitude)), be)
    for r in (KEEPER, *STRIKERS):
        n.create_subscription(Pose2D, f"/soccer/ground_truth_pose/{r}",
                              lambda m, r=r: st["pose"].__setitem__(r, (m.x, m.y, m.theta)), 10)
    pub_push = n.create_publisher(Vector3, f"/sim/push_robot_0{KEEPER[-1]}", rel)
    pub_log = n.create_publisher(String, "/sim/statelog", rel)
    end = time.monotonic() + 10
    while pub_log.get_subscription_count() == 0 and time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    state_dir = out / "state"
    pub_log.publish(String(data=f"stop"))
    rclpy.spin_once(n, timeout_sec=0.3)
    pub_log.publish(String(data=f"start {state_dir}"))
    emit("start", power=a.power, dur=a.dur, delay=a.delay)
    print(f"keeper_push_reel: recording {a.minutes} min into {out}", flush=True)

    lo, hi = (float(v) for v in a.delay.split(","))
    rng = random.Random(a.seed)
    t_end = time.monotonic() + 60 * a.minutes
    trap_since, push_at, pushed, last_model = None, None, False, ""
    hist: list[tuple[float, float, float]] = []   # (t, x, y) of the ball, last 0.3 s
    last_shot, last_sample, n_push, n_shot = 0.0, 0.0, 0, 0
    try:
        while time.monotonic() < t_end:
            rclpy.spin_once(n, timeout_sec=0.01)
            now = time.monotonic()
            model = st["model"]
            if model != last_model:
                emit("model", model=model)
                if model == TRAP_MODEL:
                    trap_since, pushed = now, False
                    push_at = now + rng.uniform(lo, hi)
                else:
                    trap_since, push_at = None, None
                last_model = model
            if push_at is not None and not pushed and now >= push_at and model == TRAP_MODEL:
                yaw = rng.uniform(-math.pi, math.pi)
                pub_push.publish(Vector3(x=a.power * math.cos(yaw), y=a.power * math.sin(yaw), z=a.dur))
                pushed, n_push = True, n_push + 1
                emit("push", force=a.power, dur=a.dur, yaw_deg=round(math.degrees(yaw), 1),
                     trap_s=round(now - trap_since, 2), keeper=st["pose"].get(KEEPER), ball=st["ball"])
                print(f"push {n_push}: {a.power:.0f} N towards {math.degrees(yaw):.0f} deg, "
                      f"{now - trap_since:.2f} s into the trap", flush=True)
            b = st["ball"]
            if b is not None:
                hist.append((now, b[0], b[1]))
                while hist and now - hist[0][0] > 0.3:
                    hist.pop(0)
                if len(hist) >= 3 and now - last_shot > 2.0:
                    t0, x0, y0 = hist[0]
                    dt = now - t0
                    if dt > 0.08:
                        vx, vy = (b[0] - x0) / dt, (b[1] - y0) / dt
                        sp = math.hypot(vx, vy)
                        near = [r for r in STRIKERS if r in st["pose"] and
                                math.hypot(st["pose"][r][0] - x0, st["pose"][r][1] - y0) < 1.0]
                        if sp >= 2.0 and vx > 0.5 and near:
                            t_cross = (GOAL_X - b[0]) / vx
                            y_cross = b[1] + vy * t_cross
                            if 0 < t_cross < 4.0 and abs(y_cross) < POST_Y + 0.3:
                                last_shot, n_shot = now, n_shot + 1
                                emit("shot", by=near[0], speed=round(sp, 2), x=round(x0, 2), y=round(y0, 2),
                                     y_cross=round(y_cross, 2), keeper=st["pose"].get(KEEPER))
                                print(f"shot {n_shot} by {near[0]} at {sp:.1f} m/s from ({x0:+.1f}, {y0:+.1f})",
                                      flush=True)
            if now - last_sample >= SAMPLE_DT:
                last_sample = now
                emit("s", ball=[round(v, 3) for v in b] if b else None, alt=st["alt"], model=model,
                     keeper=[round(v, 3) for v in st["pose"].get(KEEPER, ())] or None)
    finally:
        pub_log.publish(String(data="stop"))
        rclpy.spin_once(n, timeout_sec=0.5)
        emit("stop", pushes=n_push, shots=n_shot)
        print(f"keeper_push_reel: done, {n_push} pushes, {n_shot} shots", flush=True)


# ---- render (host) ------------------------------------------------------------------------------------------------
def grade(events: list[dict]) -> list[dict]:
    samples = [e for e in events if e["kind"] == "s"]
    walls = [e["wall"] for e in samples]
    import bisect

    def window(w0: float, w1: float) -> list[dict]:
        return samples[bisect.bisect_left(walls, w0):bisect.bisect_right(walls, w1)]

    out = []
    for e in events:
        if e["kind"] == "push":
            win = window(e["wall"], e["wall"] + 3.0)
            alts = [s["alt"] for s in win if s.get("alt") is not None]
            fell = bool(alts) and min(alts) < FALL_ALT
            out.append({**e, "fell": fell, "min_alt": round(min(alts), 2) if alts else None,
                        "result": "FELL" if fell else "stayed up"})
        elif e["kind"] == "shot":
            win = window(e["wall"], e["wall"] + 4.0)
            res = "wide / stopped short"
            for s in win:
                b = s.get("ball")
                if not b:
                    continue
                if b[0] > GOAL_X and abs(b[1]) < POST_Y:
                    res = "GOAL"
                    break
                k = s.get("keeper")
                if k and math.hypot(b[0] - k[0], b[1] - k[1]) < 0.6:
                    res = "SAVED"
                    break
                if abs(b[0]) > GOAL_X + 0.3 or abs(b[1]) > 7.0:
                    res = "wide"
                    break
            out.append({**e, "result": res})
    return out


def render(a) -> None:
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import before_after as ba
    import highlights as hl
    import side_by_side as sbs

    out = Path(a.out).resolve()
    events = [json.loads(l) for l in open(out / "events.jsonl")]
    start = next((e for e in events if e["kind"] == "start"), {})
    graded = sorted(grade(events), key=lambda e: e["wall"])
    pushes = [e for e in graded if e["kind"] == "push"][: a.max_pushes]
    shots = [e for e in graded if e["kind"] == "shot"][: a.max_shots]
    chosen = sorted(pushes + shots, key=lambda e: e["wall"])
    if not chosen:
        raise SystemExit("no pushes or shots recorded")
    sl = hl.StateLog(out / "state")
    # clips: [event - pre, event + post] in sim time, merged when they overlap
    clips: list[dict] = []
    for e in chosen:
        pre, post = (1.5, 3.5) if e["kind"] == "push" else (1.5, 3.0)
        t = sl.sim_of_wall(e["wall"])
        t0, t1 = max(sl.first, t - pre), min(sl.last, t + post)
        if clips and t0 <= clips[-1]["t1"] + 0.3:
            clips[-1]["t1"] = max(clips[-1]["t1"], t1)
            clips[-1]["events"].append((t, e))
        else:
            clips.append({"t0": t0, "t1": t1, "events": [(t, e)]})
    # high 3/4 view from the touch-line side, in front of the goal line (so not through the net): the keeper large in
    # frame, the pitch and the incoming shot to its left; tracks the keeper so a push and its recovery stay in frame
    cam = {"type": "track", "body": KEEPER, "distance": a.cam_dist, "azimuth": a.cam_az, "elevation": a.cam_elev}
    shots_json = [{"t0": round(c["t0"], 3), "t1": round(c["t1"], 3), "speed": 1.0, "camera": cam} for c in clips]
    work = out / "work"
    work.mkdir(exist_ok=True)
    tmp = work / "txt"
    tmp.mkdir(exist_ok=True)
    (work / "shots.json").write_text(json.dumps(shots_json, indent=1))
    raw = work / "raw.mp4"
    ws = ba.workspaces_root()
    hl.log(f"rendering {len(clips)} clips ({sum(c['t1'] - c['t0'] for c in clips):.0f} s)")
    hl.sim_replay(ba.container_path(out / "state", ws), work / "shots.json", raw, ws)
    f = f"fontfile='{sbs.esc_path(hl.FONT)}':" if hl.FONT else ""
    segs, pos = [], 0
    for k, c in enumerate(clips):
        frames = hl.replay_frames(c["t0"], c["t1"], 1.0)
        dur = frames / hl.FPS
        parts = [f"drawtext={f}textfile='{hl.textfile(tmp, f'{k}.t', 'Keeper (z01_trap v1.4c) vs 2 strikers (main)')}'"
                 f":x=14:y=14:fontsize=30:{hl.BOX}:expansion=none"]
        for j, (t, e) in enumerate(c["events"]):
            ct = t - c["t0"]
            nxt = c["events"][j + 1][0] - c["t0"] - 0.2 if j + 1 < len(c["events"]) else 1e9  # until the next event
            if e["kind"] == "push":
                txt = f"PUSH {e['force']:.0f} N while trapping  ->  {e['result']}"
                col = "0xff7b72" if e["fell"] else "0x7ee787"
                parts.append(f"drawtext={f}textfile='{hl.textfile(tmp, f'{k}.{j}.p', 'PUSH!')}':x=(w-text_w)/2:y=h*0.18:"
                             f"fontsize=80:fontcolor=0xffd866:box=1:boxcolor=black@0.5:boxborderw=12:expansion=none:"
                             f"enable='between(t,{ct:.2f},{ct + 0.8:.2f})'")
            else:
                txt = f"SHOT by {e['by']}  {e['speed']:.1f} m/s  ->  {e['result']}"
                col = "0xff7b72" if e["result"] == "GOAL" else "0x7ee787" if e["result"] == "SAVED" else "0xffffff"
            parts.append(f"drawtext={f}textfile='{hl.textfile(tmp, f'{k}.{j}', txt)}':x=(w-text_w)/2:y=h-text_h-24:"
                         f"fontsize=34:fontcolor={col}:box=1:boxcolor=black@0.6:boxborderw=10:expansion=none:"
                         f"enable='between(t,{max(0.0, ct - 0.2):.2f},{nxt:.2f})'")
        seg = work / f"clip{k:03d}.mp4"
        hl.ffmpeg("-ss", f"{max(0.0, (pos - 0.5) / hl.FPS):.4f}", "-t", f"{dur:.4f}", "-i", str(raw),
                  "-vf", ",".join(parts), *hl.ENC, str(seg))
        segs.append(seg)
        pos += frames
    # title and results cards
    n_fell = sum(1 for e in pushes if e["fell"])
    n_goal = sum(1 for e in shots if e["result"] == "GOAL")
    n_save = sum(1 for e in shots if e["result"] == "SAVED")
    def card(name: str, lines: list[tuple[str, int]], secs: float) -> Path:
        p = work / f"{name}.mp4"
        dt, y = [], 200
        for i, (text, size) in enumerate(lines):
            dt.append(f"drawtext={f}textfile='{hl.textfile(tmp, f'{name}{i}', text)}':x=(w-text_w)/2:y={y}:"
                      f"fontsize={size}:fontcolor=white:expansion=none")
            y += int(size * 1.6)
        hl.ffmpeg("-f", "lavfi", "-i", f"color=c=0x101418:s={hl.W}x{hl.H}:d={secs}:r={hl.FPS}", "-vf", ",".join(dt),
                  *hl.ENC, str(p))
        return p
    title = card("title", [("Keeper under pressure", 64),
                           ("robot_01: keeper-trap brain, z01_trap v1.4 candidate (TR29b 139500)", 30),
                           ("vs 2 strikers: robotcup_combine main (T4 kick)", 30),
                           (f"each trap: one {start.get('power', 0):.0f} N shove, random direction, "
                            f"{start.get('dur', 0):.2f} s", 30),
                           ("22 x 14 m pitch, ball dropped in the keeper's half when out / in", 26)], 4.0)
    results = card("results", [("Results", 60),
                               (f"pushes while trapping: {len(pushes)}, stayed up {len(pushes) - n_fell}, fell {n_fell}", 34),
                               (f"shots on goal: {len(shots)}, goals {n_goal}, saved {n_save}, "
                                f"other {len(shots) - n_goal - n_save}", 34)], 4.0)
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in [title, *segs, results]))
    final = out / "keeper_reel.mp4"
    hl.ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(final))
    summary = {"pushes": len(pushes), "fell": n_fell, "shots": len(shots), "goals": n_goal, "saved": n_save,
               "events": [{k: e.get(k) for k in ("kind", "wall", "result", "force", "yaw_deg", "trap_s", "min_alt",
                                                 "by", "speed")} for e in chosen]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    hl.log(f"wrote {final} ({sbs.duration(str(final)):.0f} s): {json.dumps({k: v for k, v in summary.items() if k != 'events'})}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--minutes", type=float, default=12.0)
    r.add_argument("--power", type=float, default=float(os.environ.get("PUSH_POWER") or 150))
    r.add_argument("--dur", type=float, default=float(os.environ.get("PUSH_DUR") or 0.2))
    r.add_argument("--delay", default="0.3,0.9", help="s after the trap starts before the push (random in range)")
    r.add_argument("--seed", type=int, default=1)
    v = sub.add_parser("render")
    v.add_argument("--out", required=True)
    v.add_argument("--max-pushes", type=int, default=20)
    v.add_argument("--max-shots", type=int, default=20)
    v.add_argument("--cam-dist", type=float, default=6.5)
    v.add_argument("--cam-elev", type=float, default=-30.0)
    v.add_argument("--cam-az", type=float, default=105.0, help="deg, MuJoCo azimuth (the direction the camera looks)")
    a = ap.parse_args()
    record(a) if a.cmd == "record" else render(a)


if __name__ == "__main__":
    main()
