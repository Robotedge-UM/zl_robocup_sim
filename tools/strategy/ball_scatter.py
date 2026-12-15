#!/usr/bin/env python3
"""Endless play: when the ball leaves the pitch or goes in, drop it at a random spot on the pitch and play on.

No kick-off, no set play, no robot is moved: the match stays in PLAYING. It turns match_manager's automatic
judging off (its panel, --manager-url) so the linesman does not start throw-ins / corners / goal kicks, keeps the
referee in PLAYING, and counts goals into the referee's score (world frame: a ball over x = +goal line is a goal in
the +x goal). The sim's own goal reset (ball back to the centre) is caught too: a jump from near a goal line to the
centre counts as that goal.

Runs on the internal domain (10) with the sim's ROS 2 environment, like keeper_drill.py:
  python3 tools/strategy/ball_scatter.py --field large
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request

import rclpy
from geometry_msgs.msg import Point, Vector3
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

FIELDS = {"small": (7.0, 4.5, 1.30), "large": (11.0, 7.0, 1.30)}  # half length, half width, goal half width
BALL_Z, TICK = 0.11, 0.05


def http(url: str, path: str, cmd: dict | None = None) -> dict:
    try:
        data = json.dumps(cmd).encode() if cmd is not None else None
        req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"},
                                     method="POST" if cmd is not None else "GET")
        with urllib.request.urlopen(req, timeout=0.5) as r:
            return json.loads(r.read() or b"{}")
    except (OSError, ValueError):
        return {}


class Ball(Node):
    def __init__(self):
        super().__init__("ball_scatter")
        self.pub_pose = self.create_publisher(Point, "/sim/set_ball_pose", 10)
        self.pub_twist = self.create_publisher(Vector3, "/sim/set_ball_twist", 10)
        self.ball: tuple[float, float, float] | None = None
        self.create_subscription(Point, "/sim/ball_pose", self._on_ball,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _on_ball(self, m: Point) -> None:
        self.ball = (m.x, m.y, m.z)

    def drop(self, x: float, y: float) -> None:
        for _ in range(4):  # idempotent re-sends, like match_manager
            self.pub_pose.publish(Point(x=x, y=y, z=BALL_Z))
            self.pub_twist.publish(Vector3(x=0.0, y=0.0, z=0.0))
            time.sleep(0.05)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--field", choices=sorted(FIELDS), default="large")
    ap.add_argument("--inset", type=float, default=1.0, help="m: random spots stay this far inside the lines")
    ap.add_argument("--confirm", type=float, default=0.3, help="s the ball must stay out before it is dropped again")
    ap.add_argument("--referee-url", default="http://127.0.0.1:8090")
    ap.add_argument("--manager-url", default="http://127.0.0.1:8092")
    ap.add_argument("--half", choices=("all", "+x", "-x"), default="all",
                    help="drop only in this half (world frame; the keeper's team A defends +x)")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    hx, hy, gy = FIELDS[a.field]
    rng = random.Random(a.seed)
    rclpy.init()
    node = Ball()
    last_auto_off, out_since, prev, n = 0.0, None, None, 0
    print(f"ball_scatter: {a.field} pitch, random drops within {hx - a.inset:.1f} x {hy - a.inset:.1f} m, half {a.half}", flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=TICK)
        now = time.monotonic()
        if now - last_auto_off > 5.0:  # keep the linesman off (and the referee in PLAYING), also after a restart
            last_auto_off = now
            http(a.manager_url, "/api/command", {"cmd": "set_auto", "on": False})
            snap = http(a.referee_url, "/api/snapshot")
            if snap and (snap.get("state_name") != "PLAYING" or snap.get("secondary_name") not in (None, "NONE")):
                http(a.referee_url, "/api/command", {"cmd": "cancel_freekick"})
                http(a.referee_url, "/api/command", {"cmd": "patch", "patch": {"state": 3, "secondary_state": 0}})
        if node.ball is None:
            continue
        x, y, _z = node.ball
        goal_side = 0
        # the sim's own goal reset: near a goal line one tick, at the centre the next
        if prev is not None and abs(prev[0]) > hx - 0.6 and abs(prev[1]) < gy + 0.3 and math.hypot(x, y) < 0.3:
            goal_side = 1 if prev[0] > 0 else -1
        prev = (x, y)
        out = abs(x) > hx or abs(y) > hy
        if not goal_side:
            if not out:
                out_since = None
                continue
            out_since = out_since or now
            if now - out_since < a.confirm:
                continue
            if abs(x) > hx and abs(y) < gy:
                goal_side = 1 if x > 0 else -1
        out_since = None
        n += 1
        why = "out"
        if goal_side:
            snap = http(a.referee_url, "/api/snapshot")
            # world frame: team A (our) defends +x (the sim launcher's convention, as in keeper_drill.py)
            key = "opp_score" if goal_side > 0 else "our_score"
            if snap:
                http(a.referee_url, "/api/command", {"cmd": "patch", "patch": {key: int(snap.get(key, 0)) + 1}})
            why = f"goal in the {'+x' if goal_side > 0 else '-x'} goal ({key} +1)"
        lo, hi = {"all": (-(hx - a.inset), hx - a.inset), "+x": (0.5, hx - a.inset), "-x": (-(hx - a.inset), -0.5)}[a.half]
        nx, ny = rng.uniform(lo, hi), rng.uniform(-(hy - a.inset), hy - a.inset)
        node.drop(nx, ny)
        prev = (nx, ny)
        print(f"{time.strftime('%H:%M:%S')} #{n} ball {why} at ({x:+.2f}, {y:+.2f}) -> dropped at ({nx:+.2f}, {ny:+.2f})",
              flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
