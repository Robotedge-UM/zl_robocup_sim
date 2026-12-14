"""referee_core 单元测试（标准库 unittest，无 ROS）。

运行: cd referee_ui/app && python3 -m unittest
"""

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import referee_core as rc  # noqa: E402
from referee_core import RefereeSim  # noqa: E402

OUR, OPP = 29, 30


def make(version=20, **kw):
    sim = RefereeSim(team_id=OUR, opponent_team_id=OPP, players_per_team=3,
                     protocol_version=version, **kw)
    sim.state = rc.STATE_PLAYING
    return sim


def fields(pkt):
    """(state, stopped, setPlay, gamePhase, kickingTeam)"""
    return pkt[10], pkt[8], pkt[11], pkt[9], pkt[13]


def start_fk(sim, secondary, team, t0=100.0, wait_kicker=False):
    sim.begin_freekick(secondary, team, wait_kicker=wait_kicker)
    sim._fk_stage_start = t0
    sim._advance_freekick(t0)


class V20PacketTests(unittest.TestCase):
    def test_default_is_v20(self):
        self.assertEqual(RefereeSim().protocol_version, 20)

    def test_length_header_version(self):
        pkt = make().build_packet()
        self.assertEqual(len(pkt), 158)
        self.assertEqual(pkt[:4], b"RGme")
        self.assertEqual(pkt[4], 20)
        self.assertEqual(pkt[6], 3)         # playersPerTeam
        self.assertEqual(pkt[12], 1)        # firstHalf

    def test_basic_fields(self):
        sim = make()
        sim.our_score, sim.opp_score = 2, 5
        sim.secs_remaining = 321
        sim.kick_off_team = OPP
        pkt = sim.build_packet()
        self.assertEqual(fields(pkt), (rc.STATE_PLAYING, 0, 0, 0, OPP))
        self.assertEqual(struct.unpack_from("<hh", pkt, 14), (321, 0))
        t0, t1 = 18, 88
        self.assertEqual((pkt[t0], pkt[t0 + 1], pkt[t0 + 2], pkt[t0 + 3], pkt[t0 + 4]),
                         (OUR, 0, 0, 1, 2))
        self.assertEqual((pkt[t1], pkt[t1 + 1], pkt[t1 + 2], pkt[t1 + 3], pkt[t1 + 4]),
                         (OPP, 1, 1, 1, 5))
        self.assertEqual(struct.unpack_from("<H", pkt, t0 + 8)[0], 1200)
        self.assertEqual(struct.unpack_from("<H", pkt, t1 + 8)[0], 1200)

    def test_penalty_slots(self):
        sim = make()
        sim.penalize_our_players = {2}
        pkt = sim.build_packet()
        slot = lambda team_off, j: pkt[team_off + 10 + j * 3: team_off + 13 + j * 3]
        self.assertEqual(slot(18, 0), bytes([0, 0, 0]))
        self.assertEqual(slot(18, 1), bytes([15, 40, 0]))
        self.assertEqual(slot(18, 2), bytes([0, 0, 0]))
        for j in range(3, 20):
            self.assertEqual(slot(18, j)[0], 13)
            self.assertEqual(slot(88, j)[0], 13)
        self.assertEqual(slot(88, 1)[0], 0)

    def test_timeout_phase(self):
        sim = make()
        sim.secondary_state = rc.STATE2_TIMEOUT
        self.assertEqual(fields(sim.build_packet()), (rc.STATE_PLAYING, 0, 0, 3, OUR))

    def test_setplay_codes(self):
        expected = {rc.STATE2_DIRECT_FREEKICK: 1, rc.STATE2_INDIRECT_FREEKICK: 2,
                    rc.STATE2_PENALTYKICK: 3, rc.STATE2_THROW_IN: 4,
                    rc.STATE2_GOAL_KICK: 5, rc.STATE2_CORNER_KICK: 6}
        for sec, code in expected.items():
            sim = make()
            sim.secondary_state = sec
            self.assertEqual(sim.build_packet()[11], code, sec)


class V20FreekickTests(unittest.TestCase):
    def check_sequence(self, team):
        sim = make()
        start_fk(sim, rc.STATE2_GOAL_KICK, team)
        want = [
            (rc.STATE_PLAYING, 1),   # STOP: ball placement
            (rc.STATE_READY, 0),
            (rc.STATE_SET, 0),
        ]
        t = 100.0
        durs = [d for _s, d in rc.FREEKICK_STAGES]
        for (state, stopped), dur in zip(want, durs):
            sim._advance_freekick(t + 0.01)
            self.assertEqual(fields(sim.build_packet()), (state, stopped, 5, 0, team))
            self.assertEqual(sim.state, rc.STATE_PLAYING)   # internal state untouched
            t += dur
        # RELEASED: PLAYING, not stopped, setPlay still set
        sim._advance_freekick(t + 0.01)
        self.assertTrue(sim._fk_released)
        self.assertEqual(fields(sim.build_packet()), (rc.STATE_PLAYING, 0, 5, 0, team))
        self.assertEqual(sim.secondary_state, rc.STATE2_GOAL_KICK)
        return sim, t

    def test_goal_kick_opponent(self):
        self.check_sequence(OPP)

    def test_goal_kick_our_team(self):
        self.check_sequence(OUR)

    def test_released_ends_on_ball_in_play(self):
        sim, t = self.check_sequence(OPP)
        sim.note_ball_in_play()
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)
        self.assertEqual(fields(sim.build_packet()), (rc.STATE_PLAYING, 0, 0, 0, OPP))
        self.assertFalse(sim.snapshot()["freekick_released"])

    def test_released_ends_on_timeout(self):
        sim, t = self.check_sequence(OPP)
        sim._advance_freekick(t + rc.FREEKICK_RELEASE_TIMEOUT - 1.0)
        self.assertTrue(sim._fk_released)
        sim._advance_freekick(t + rc.FREEKICK_RELEASE_TIMEOUT + 0.5)
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)
        self.assertEqual(sim.build_packet()[11], 0)

    def test_ball_in_play_ignored_before_release(self):
        sim = make()
        start_fk(sim, rc.STATE2_GOAL_KICK, OPP)
        sim.note_ball_in_play()
        self.assertEqual(sim.secondary_state, rc.STATE2_GOAL_KICK)
        self.assertEqual(sim._fk_stage, 0)

    def test_wait_kicker_then_released(self):
        sim = make()
        start_fk(sim, rc.STATE2_CORNER_KICK, OUR, wait_kicker=True)
        sim._advance_freekick(100.0 + 1.6)          # STOP done -> GET_READY, held
        self.assertEqual(fields(sim.build_packet())[0], rc.STATE_READY)
        sim._advance_freekick(100.0 + 10.0)
        self.assertEqual(fields(sim.build_packet())[0], rc.STATE_READY)
        sim.note_kicker_ready()
        sim._advance_freekick(100.0 + 11.0)         # -> SET
        self.assertEqual(fields(sim.build_packet())[0], rc.STATE_SET)
        sim._advance_freekick(100.0 + 11.0 + 2.6)   # -> RELEASED
        self.assertTrue(sim._fk_released)
        self.assertEqual(sim.build_packet()[11], 6)

    def test_cancel_goal_and_restart_clear_released(self):
        for how in ("cancel", "goal", "restart", "patch"):
            sim, _ = self.check_sequence(OPP)
            if how == "cancel":
                sim.cancel_freekick()
            elif how == "goal":
                sim.apply_goal(1, 0)
            elif how == "restart":
                sim.begin_goal_restart()
            else:
                sim.update({"secondary_state": rc.STATE2_NORMAL})
            self.assertFalse(sim._fk_released, how)
            self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL, how)

    def test_leaving_playing_cancels_released(self):
        sim, t = self.check_sequence(OPP)
        sim.state = rc.STATE_SET
        sim._advance_freekick(t + 1.0)
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)

    def test_snapshot_exposes_fields(self):
        sim = make()
        snap = sim.snapshot()
        self.assertEqual(snap["protocol_version"], 20)
        self.assertFalse(snap["freekick_released"])

    def test_disabled_while_released_cancels(self):
        sim, t = self.check_sequence(OPP)
        sim.enabled = False
        sim._advance_freekick(t + 1.0)
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)

    def test_begin_freekick_while_released_restarts(self):
        sim, t = self.check_sequence(OPP)
        sim.begin_freekick(rc.STATE2_THROW_IN, OUR)
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim._fk_stage, 0)
        self.assertEqual(sim.secondary_state, rc.STATE2_THROW_IN)
        self.assertEqual(sim.secondary_sub, 0)

    def test_update_interrupt_ends_released_fully(self):
        for patch in ({"kick_off_team": OUR}, {"state": rc.STATE_PLAYING}):
            sim, _ = self.check_sequence(OPP)
            sim.update(patch)
            self.assertFalse(sim._fk_released)
            self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)
            self.assertEqual(sim.secondary_sub, 0)
            st, stopped, set_play, _p, _k = fields(sim.build_packet())
            self.assertEqual(set_play, 0)
            self.assertEqual((st, stopped), (rc.STATE_PLAYING, 0))

    def test_update_state3_ends_released_fully(self):
        sim, _ = self.check_sequence(OPP)
        sim.update({"state": 3})
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)
        self.assertEqual(sim.secondary_sub, 0)
        self.assertEqual(sim.build_packet()[11], 0)

    def test_manual_release_and_timeout(self):
        sim = make()
        sim.update({"secondary_state": rc.STATE2_CORNER_KICK, "secondary_sub": 2})
        self.assertEqual(sim.build_packet()[10], rc.STATE_SET)
        self.assertTrue(sim.release_freekick())
        self.assertEqual(fields(sim.build_packet())[:3], (rc.STATE_PLAYING, 0, 6))
        t = sim._fk_release_start
        sim._advance_freekick(t + rc.FREEKICK_RELEASE_TIMEOUT + 0.5)
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)

    def test_release_requires_freekick_and_v20(self):
        self.assertFalse(make().release_freekick())
        sim = make(12)
        sim.update({"secondary_state": rc.STATE2_CORNER_KICK})
        self.assertFalse(sim.release_freekick())

    def test_gc_ui_commands(self):
        import gc_ui
        sim, _ = self.check_sequence(OPP)
        gc_ui.apply_command(sim, {"cmd": "ball_in_play"})
        self.assertFalse(sim._fk_released)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)
        with self.assertRaises(ValueError):
            gc_ui.apply_command(sim, {"cmd": "release_freekick"})
        sim.update({"secondary_state": rc.STATE2_THROW_IN})
        self.assertTrue(gc_ui.apply_command(sim, {"cmd": "release_freekick"})["ok"])
        self.assertTrue(sim._fk_released)

    def test_clock_finished_no_setplay_packet(self):
        sim, t = self.check_sequence(OPP)
        sim.secs_remaining = 1
        sim._clock_last = 0.0
        sim._clock_acc = 0.0
        sim._advance_clock(1.5)       # -> FINISHED
        self.assertEqual(sim.state, rc.STATE_FINISHED)
        sim._advance_freekick(t + 1.0)
        pkt = sim.build_packet()
        self.assertEqual(pkt[10], rc.STATE_FINISHED)
        self.assertEqual(pkt[11], 0)


class V12Tests(unittest.TestCase):
    def test_packet(self):
        sim = make(12)
        pkt = sim.build_packet()
        self.assertEqual(len(pkt), 688)
        self.assertEqual(pkt[:4], b"RGme")
        self.assertEqual(pkt[4], 12)
        self.assertEqual(sim.snapshot()["protocol_version"], 12)

    def test_penalty_slots_v12(self):
        sim = make(12)
        self.assertEqual(sim._penalty_slots({1})[:4], [15, 0, 0, 14])

    def test_no_released_stage(self):
        sim = make(12)
        start_fk(sim, rc.STATE2_GOAL_KICK, OPP)
        t = 100.0
        for _sub, dur in rc.FREEKICK_STAGES:
            sim._advance_freekick(t + 0.01)
            self.assertEqual(sim.secondary_state, rc.STATE2_GOAL_KICK)
            t += dur
        sim._advance_freekick(t + 0.01)
        self.assertFalse(sim._fk_released)
        self.assertIsNone(sim._fk_stage)
        self.assertEqual(sim.secondary_state, rc.STATE2_NORMAL)
        self.assertEqual(sim.secondary_sub, 0)

    def test_sub_stages_v12(self):
        sim = make(12)
        start_fk(sim, rc.STATE2_GOAL_KICK, OPP)
        self.assertEqual(sim.secondary_sub, 0)
        sim._advance_freekick(100.0 + 1.6)
        self.assertEqual(sim.secondary_sub, 1)
        sim._advance_freekick(100.0 + 1.5 + 6.1)
        self.assertEqual(sim.secondary_sub, 2)
        self.assertEqual(sim.build_packet()[9], rc.STATE_PLAYING)  # v12 state unchanged


if __name__ == "__main__":
    unittest.main()
