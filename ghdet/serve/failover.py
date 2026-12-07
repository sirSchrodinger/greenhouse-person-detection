"""Failover controller skeleton: who serves detection, the box at the site (EDGE) or a standby machine?

Our setup: a small PC at the greenhouse runs the detector (the edge); a machine elsewhere can run a
reduced service if the edge dies. The link between them is a mobile-network uplink that drops
often. The hard part is not switching; it is NOT switching when the uplink, rather than the edge,
is down, and not flapping. This module is the decision logic of the deployed controller, reduced to
what does not depend on our machines. It runs once a minute (a timer calls `tick()`).

Witnesses, gathered by a `probes` object you provide:
    hb()        -> (age_s or None, parsed dict or None)   the edge's heartbeat file, as received
                   parsed: boot_id, mode ("active" | "warm" | "shadow"), epoch_seen, cap_ok, inf_ok, q_oldest
    site()      -> bool    a second device at the site answers (if it does not, the uplink is down)
    self_net()  -> bool    the standby's own network is fine
    uptime()    -> float   standby uptime in s (no judgement during boot grace)

Verdict table (pure function of witnesses + trackers):
    heartbeat fresh, boot id changed            EDGE_REBOOTED
    heartbeat fresh, capture/inference/queue bad DEGRADED
    heartbeat fresh                             OK
    stale, own network bad                      SELF_DOWN     (no action)
    stale, site device unreachable              UPLINK_DOWN   (no action: the edge keeps recording)
    stale, in boot grace                        STALE_PENDING
    stale for < STALE_EVALS ticks, or site not
      reachable in each of the last SITE_LAST_N STALE_PENDING
    otherwise                                   EDGE_DOWN
The stale counter only counts ticks in which EDGE_DOWN was possible (site reachable, own network
fine); without that, the first minutes after an uplink outage look like a dead edge, because the
site device answers before the edge's heartbeat sender has reconnected.

Modes: STANDBY (never leaves by itself; `declare_edge()` is an operator command), EDGE, FALLBACK,
FROZEN (observe only). EDGE_DOWN in EDGE: one remote heal attempt (restart the edge's services) and
a wait, then FALLBACK. FALLBACK back to EDGE only when the edge is OK for the whole recovery window
(15 -> 30 -> 60 -> 240 min as fallbacks repeat within 24 h), reports mode "warm" (running but
fenced) and has seen the current epoch.

Fencing: every switch increments an epoch and publishes {epoch, active} (`publish_epoch`). The
receiver of events accepts only the active side's events at the current epoch, so a zombie edge
that comes back cannot double-post.

Dry run is the default: without `live=True`, every action is recorded as "WOULD: ..." and the mode
does not change. Run it dry for a few days and read the decision log before going live.
"""
import time

STANDBY, EDGE, FALLBACK, FROZEN = "STANDBY", "EDGE", "FALLBACK", "FROZEN"
OK, DEGRADED, UPLINK_DOWN, SELF_DOWN = "OK", "DEGRADED", "UPLINK_DOWN", "SELF_DOWN"
EDGE_DOWN, EDGE_REBOOTED, STALE_PENDING = "EDGE_DOWN", "EDGE_REBOOTED", "STALE_PENDING"
RECOVER_WINDOWS_MIN = (15, 30, 60, 240)


class Cfg(object):
    HB_FRESH_S = 150.0          # heartbeat younger than this is fresh
    STALE_EVALS = 3             # stale ticks (with the site reachable) before EDGE_DOWN
    SITE_LAST_N = 3             # the site device must have answered in each of the last N ticks
    BOOT_GRACE_S = 300.0
    OBS_GAP_S = 300.0           # a longer gap between ticks restarts the counters
    QUORUM = 2                  # cameras that must have fresh capture / inference
    QUEUE_OLDEST_S = 600.0
    HEAL_WAIT_S = 300.0
    FLAP_WINDOW_S = 86400.0
    FLAP_FREEZE_N = 4           # the n-th fallback within the window freezes the controller in FALLBACK
    DEGRADED_NOTIFY_S = 900.0
    UPLINK_NOTE_S = 6 * 3600.0

    def __init__(self, **over):
        for k, v in over.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


class Actions(object):
    """Every side effect goes through here. live=False records "WOULD: ..." instead of acting."""

    def __init__(self, live=False, heal=None, publish=None, notify=None):
        self.live = live
        self._heal, self._publish, self._notify = heal, publish, notify
        self.log = []

    def _do(self, desc, fn, *args):
        if not self.live:
            self.log.append("WOULD: " + desc)
            return False
        self.log.append("DO: " + desc)
        if fn:
            fn(*args)
        return True

    def heal_edge(self):
        return self._do("restart the edge services once", self._heal)

    def publish_epoch(self, epoch, active):
        return self._do("publish epoch=%d active=%s" % (epoch, active), self._publish, epoch, active)

    def notify(self, text):
        self.log.append("NOTIFY: " + text)
        if self._notify:
            self._notify(text)


def new_state():
    return {"mode": STANDBY, "base_mode": None, "epoch": 0, "active": "standby", "stale": 0, "site_hist": [],
            "last_boot_id": None, "ok_since": None, "last_eval": None, "heal": {}, "flaps": [],
            "recover_window_min": RECOVER_WINDOWS_MIN[0], "freeze_after": False, "degraded_since": None,
            "uplink_since": None}


class Controller(object):
    def __init__(self, probes, actions, cfg=None, state=None, clock=time.time):
        self.p, self.act, self.c = probes, actions, cfg or Cfg()
        self.st = state or new_state()
        self.clock = clock

    # ---------------------------------------------------------------- witnesses and verdict
    def gather(self, now):
        age, parsed = self.p.hb()
        w = {"hb_age": age, "hb": parsed, "site": bool(self.p.site()), "self": bool(self.p.self_net()),
             "uptime": float(self.p.uptime()), "rebooted": False}
        w["boot_grace"] = w["uptime"] < self.c.BOOT_GRACE_S
        return w

    def fresh(self, w):
        return w["hb_age"] is not None and w["hb_age"] <= self.c.HB_FRESH_S and w["hb"] is not None

    def update_trackers(self, w, now):
        st, c = self.st, self.c
        if st["last_eval"] is not None and (now - st["last_eval"] > c.OBS_GAP_S or now < st["last_eval"]):
            st["stale"], st["site_hist"] = 0, []
        if self.fresh(w):
            st["stale"] = 0
        elif w["self"] and w["site"] and not w["boot_grace"]:
            st["stale"] += 1
        else:
            st["stale"] = 0
        st["site_hist"] = (st["site_hist"] + [w["site"]])[-c.SITE_LAST_N:]
        if self.fresh(w) and w["hb"].get("boot_id"):
            if st["last_boot_id"] and w["hb"]["boot_id"] != st["last_boot_id"]:
                w["rebooted"] = True
            st["last_boot_id"] = w["hb"]["boot_id"]

    def degraded_reasons(self, hb):
        c, r = self.c, []
        if (hb.get("cap_ok") or 0) < c.QUORUM:
            r.append("capture %s cams" % hb.get("cap_ok"))
        if (hb.get("inf_ok") or 0) < c.QUORUM:
            r.append("inference %s cams" % hb.get("inf_ok"))
        # a warm or shadow edge holds its events on purpose, so its queue age says nothing
        if hb.get("mode") not in ("warm", "shadow") and (hb.get("q_oldest") is None or hb["q_oldest"] > c.QUEUE_OLDEST_S):
            r.append("queue oldest %s s" % hb.get("q_oldest"))
        return r

    def judge(self, w):
        st, c = self.st, self.c
        if self.fresh(w):
            if w["rebooted"]:
                return EDGE_REBOOTED, ["boot id changed"]
            r = self.degraded_reasons(w["hb"])
            return (DEGRADED, r) if r else (OK, [])
        why = "heartbeat %s" % ("missing" if w["hb_age"] is None else "age %.0f s" % w["hb_age"])
        if not w["self"]:
            return SELF_DOWN, [why, "own network bad"]
        if not w["site"]:
            return UPLINK_DOWN, [why, "site device unreachable"]
        if w["boot_grace"]:
            return STALE_PENDING, [why, "boot grace"]
        need = []
        if st["stale"] < c.STALE_EVALS:
            need.append("stale %d/%d" % (st["stale"], c.STALE_EVALS))
        if len(st["site_hist"]) < c.SITE_LAST_N or not all(st["site_hist"]):
            need.append("site history %s" % st["site_hist"])
        if need:
            return STALE_PENDING, [why] + need
        return EDGE_DOWN, [why, "stale x%d" % st["stale"], "site reachable", "own network ok"]

    # ---------------------------------------------------------------- one tick
    def tick(self):
        now = self.clock()
        st = self.st
        w = self.gather(now)
        self.update_trackers(w, now)
        verdict, reasons = self.judge(w)
        if verdict == OK:
            st["ok_since"] = st["ok_since"] or now
        elif verdict == EDGE_REBOOTED:
            st["ok_since"] = now
        else:
            st["ok_since"] = None
        rec = {"t": now, "mode": st["mode"], "verdict": verdict, "reasons": reasons, "action": "none",
               "epoch": st["epoch"], "live": self.act.live}
        if st["mode"] == EDGE:
            self._edge(w, verdict, reasons, now, rec)
        elif st["mode"] == FALLBACK:
            self._fallback(w, verdict, now, rec)
        elif st["mode"] == STANDBY and verdict == EDGE_DOWN:
            rec["action"] = "none (standby: would heal once, then fall back, if the edge were serving)"
        st["last_eval"] = now
        return rec

    def _edge(self, w, verdict, reasons, now, rec):
        st, c = self.st, self.c
        if verdict in (OK, EDGE_REBOOTED):
            st["heal"].pop("wait_until", None)
            st["heal"].pop("attempted_at", None)
            st["degraded_since"] = st["uplink_since"] = None
        if verdict not in (UPLINK_DOWN, SELF_DOWN):
            st["uplink_since"] = None
        if verdict == DEGRADED:
            st["degraded_since"] = st["degraded_since"] or now
            if now - st["degraded_since"] >= c.DEGRADED_NOTIFY_S:
                rec["action"] = "notify: edge degraded"
                self.act.notify("edge degraded for %d min (%s)" % ((now - st["degraded_since"]) / 60, "; ".join(reasons)))
        elif verdict in (UPLINK_DOWN, SELF_DOWN):
            st["uplink_since"] = st["uplink_since"] or now
            rec["action"] = "none (%s: no action by design)" % verdict
            if now - st["uplink_since"] >= c.UPLINK_NOTE_S:
                self.act.notify("no contact with the site for %d h; the edge keeps recording and queueing"
                                % ((now - st["uplink_since"]) / 3600))
        elif verdict == EDGE_DOWN:
            h = st["heal"]
            if h.get("wait_until") and now < h["wait_until"]:
                rec["action"] = "waiting for the heal (%.0f s left)" % (h["wait_until"] - now)
                return
            if not h.get("attempted_at"):
                h["attempted_at"], h["wait_until"] = now, now + c.HEAL_WAIT_S
                self.act.heal_edge()
                rec["action"] = "heal attempt, wait %d s" % c.HEAL_WAIT_S
                return
            self._begin_fallback(now, rec, reasons)

    def _begin_fallback(self, now, rec, reasons):
        st, c = self.st, self.c
        if not self.act.live:
            rec["action"] = "WOULD: FALLBACK (dry run, nothing changed)"
            self.act.log.append("WOULD: FALLBACK")
            return
        flaps = [t for t in st["flaps"] if now - t < c.FLAP_WINDOW_S] + [now]
        st["flaps"] = flaps
        n = len(flaps)
        st["recover_window_min"] = RECOVER_WINDOWS_MIN[min(n, len(RECOVER_WINDOWS_MIN)) - 1]
        st["freeze_after"] = n >= c.FLAP_FREEZE_N
        st["epoch"] += 1
        st["active"] = "standby"
        st["mode"] = FALLBACK
        st["heal"] = {}
        self.act.publish_epoch(st["epoch"], st["active"])
        self.act.notify("EDGE_DOWN (%s) -> FALLBACK #%d in 24 h, recovery window %d min"
                        % ("; ".join(reasons), n, st["recover_window_min"]))
        rec["action"] = "FALLBACK #%d, epoch %d" % (n, st["epoch"])
        if st["freeze_after"]:
            st["base_mode"], st["mode"] = FALLBACK, FROZEN
            self.act.notify("%d fallbacks in 24 h: frozen in FALLBACK until an operator unfreezes" % n)

    def _fallback(self, w, verdict, now, rec):
        st = self.st
        hb = w["hb"] or {}
        window = st["recover_window_min"] * 60
        stable = 0 if st["ok_since"] is None else now - st["ok_since"]
        cond = {"verdict_ok": verdict == OK, "stable_for_window": stable >= window,
                "edge_warm": hb.get("mode") == "warm", "edge_knows_epoch": hb.get("epoch_seen") == st["epoch"],
                "own_network": w["self"]}
        rec["handback"] = cond
        if not all(cond.values()):
            return
        if not self.act.live:
            rec["action"] = "WOULD: hand back to EDGE (dry run)"
            self.act.log.append("WOULD: HANDBACK")
            return
        st["epoch"] += 1
        st["active"] = "edge"
        st["mode"] = EDGE
        self.act.publish_epoch(st["epoch"], st["active"])
        rec["action"] = "HANDBACK, epoch %d" % st["epoch"]

    # ---------------------------------------------------------------- operator commands
    def declare_edge(self):
        """STANDBY -> EDGE. The controller never takes this step by itself."""
        st = self.st
        if st["mode"] != STANDBY:
            return False
        st["epoch"] += 1
        st["active"] = "edge"
        if not self.act.live:
            self.act.log.append("WOULD: declare EDGE, epoch %d" % st["epoch"])
            st["epoch"] -= 1
            st["active"] = "standby"
            return False
        st["mode"] = EDGE
        self.act.publish_epoch(st["epoch"], st["active"])
        return True

    def unfreeze(self):
        st = self.st
        if st["mode"] == FROZEN:
            st["mode"], st["base_mode"] = st["base_mode"] or STANDBY, None
            st["flaps"] = []
