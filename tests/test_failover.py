import unittest

from ghdet.serve import failover as F

GOOD_HB = {"boot_id": "b1", "mode": "active", "epoch_seen": 1, "cap_ok": 3, "inf_ok": 3, "q_oldest": 5.0}


class Probes(object):
    def __init__(self):
        self.age, self.hbd, self.site_ok, self.net_ok, self.up = 10.0, dict(GOOD_HB), True, True, 10000.0

    def hb(self):
        return self.age, (dict(self.hbd) if self.hbd is not None else None)

    def site(self):
        return self.site_ok

    def self_net(self):
        return self.net_ok

    def uptime(self):
        return self.up


class Clock(object):
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def ctl(live=True, mode=F.EDGE, epoch=1):
    p, clk = Probes(), Clock()
    st = F.new_state()
    st["mode"], st["epoch"], st["active"] = mode, epoch, ("edge" if mode == F.EDGE else "standby")
    c = F.Controller(p, F.Actions(live=live), state=st, clock=clk)
    return c, p, clk


def ticks(c, clk, n, dt=60.0):
    out = []
    for _ in range(n):
        clk.t += dt
        out.append(c.tick())
    return out


class Verdicts(unittest.TestCase):
    def test_table(self):
        c, p, clk = ctl()
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.OK)
        p.hbd["inf_ok"] = 1
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.DEGRADED)
        p.hbd = dict(GOOD_HB, boot_id="b2")
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.EDGE_REBOOTED)
        p.age = None
        p.net_ok = False
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.SELF_DOWN)
        p.net_ok, p.site_ok = True, False
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.UPLINK_DOWN)

    def test_warm_edge_queue_age_is_not_judged(self):
        c, p, clk = ctl()
        p.hbd.update(mode="warm", q_oldest=None)
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.OK)

    def test_uplink_recovery_does_not_look_like_a_dead_edge(self):
        """Site device back before the edge's heartbeat: stale ticks during the outage do not count."""
        c, p, clk = ctl()
        p.age, p.site_ok = None, False
        ticks(c, clk, 10)
        p.site_ok = True
        v = [r["verdict"] for r in ticks(c, clk, 2)]
        self.assertEqual(v, [F.STALE_PENDING, F.STALE_PENDING])
        p.age = 5.0
        self.assertEqual(ticks(c, clk, 1)[0]["verdict"], F.OK)


class Policy(unittest.TestCase):
    def test_heal_once_then_fallback_with_epoch_bump(self):
        c, p, clk = ctl()
        p.age = None
        recs = ticks(c, clk, 3)
        self.assertEqual(recs[-1]["verdict"], F.EDGE_DOWN)
        self.assertIn("heal attempt", recs[-1]["action"])
        self.assertIn("waiting", ticks(c, clk, 1)[0]["action"])
        clk.t += F.Cfg.HEAL_WAIT_S
        r = c.tick()
        self.assertIn("FALLBACK #1", r["action"])
        self.assertEqual((c.st["mode"], c.st["epoch"], c.st["active"]), (F.FALLBACK, 2, "standby"))
        self.assertIn("DO: publish epoch=2 active=standby", c.act.log)

    def test_dry_run_changes_nothing(self):
        c, p, clk = ctl(live=False)
        p.age = None
        ticks(c, clk, 3)
        clk.t += F.Cfg.HEAL_WAIT_S
        r = c.tick()
        self.assertIn("WOULD: FALLBACK", r["action"])
        self.assertEqual((c.st["mode"], c.st["epoch"]), (F.EDGE, 1))
        self.assertTrue(all(not x.startswith("DO:") for x in c.act.log))

    def test_uplink_down_never_falls_back(self):
        c, p, clk = ctl()
        p.age, p.site_ok = None, False
        recs = ticks(c, clk, 30)
        self.assertTrue(all(r["verdict"] == F.UPLINK_DOWN for r in recs))
        self.assertEqual(c.st["mode"], F.EDGE)

    def test_handback_needs_a_stable_warm_edge_that_knows_the_epoch(self):
        c, p, clk = ctl(mode=F.FALLBACK, epoch=2)
        c.st["recover_window_min"] = 15
        p.hbd.update(mode="warm", epoch_seen=1)            # warm but has not seen epoch 2
        ticks(c, clk, 20)
        self.assertEqual(c.st["mode"], F.FALLBACK)
        p.hbd["epoch_seen"] = 2
        recs = ticks(c, clk, 16)
        self.assertEqual(c.st["mode"], F.EDGE)
        self.assertEqual(c.st["epoch"], 3)
        self.assertTrue(any("HANDBACK" in r["action"] for r in recs))

    def test_recovery_window_grows_and_freezes(self):
        c, p, clk = ctl()
        for n in range(1, 5):
            c.st["mode"] = F.EDGE
            c.st["heal"] = {"attempted_at": clk.t, "wait_until": clk.t}
            c._begin_fallback(clk.t, {}, ["test"])
            clk.t += 600
            self.assertEqual(c.st["recover_window_min"], F.RECOVER_WINDOWS_MIN[min(n, 4) - 1])
        self.assertEqual(c.st["mode"], F.FROZEN)
        c.unfreeze()
        self.assertEqual(c.st["mode"], F.FALLBACK)

    def test_standby_never_leaves_by_itself(self):
        c, p, clk = ctl(mode=F.STANDBY, epoch=0)
        p.age = None
        ticks(c, clk, 20)
        self.assertEqual(c.st["mode"], F.STANDBY)
        self.assertTrue(c.declare_edge())
        self.assertEqual((c.st["mode"], c.st["epoch"]), (F.EDGE, 1))


if __name__ == "__main__":
    unittest.main()
