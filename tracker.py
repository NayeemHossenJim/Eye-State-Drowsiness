"""Turns per-frame open/closed detections into drowsiness signals.

Think of it like a smoke detector: one wisp of smoke (a blink) is ignored,
sustained smoke (eyes shut for ~1.5 s) sets off the alarm.
"""


class DrowsinessTracker:
    def __init__(self, perclos_window=10.0, blink_min=0.05, blink_max=0.6, lost_after=1.0):
        self.perclos_window = perclos_window   # seconds of history for PERCLOS
        self.blink_min = blink_min             # shortest closure counted as a blink
        self.blink_max = blink_max             # longer closures are not blinks
        self.lost_after = lost_after           # seconds without eyes before resetting
        self.reset()

    def reset(self):
        self.closed_since = None
        self.last_eyes_seen = None
        self.alerting = False
        self.blinks = 0
        self.alerts = 0
        self.hist = []          # (timestamp, 1 if closed else 0)
        self.last_t = None
        self.fps = 0.0

    def update(self, n_open, n_closed, now, alert_after=1.5):
        # FPS (smoothed)
        if self.last_t is not None and now > self.last_t:
            inst = 1.0 / (now - self.last_t)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self.last_t = now

        # Frame-level eye state. Ties count as open (fewer false alarms).
        if n_open + n_closed == 0:
            eye_state = "none"
        elif n_closed > n_open:
            eye_state = "closed"
        else:
            eye_state = "open"

        newly_alerted = False
        if eye_state == "closed":
            if self.closed_since is None:
                self.closed_since = now
            self.last_eyes_seen = now
        elif eye_state == "open":
            if self.closed_since is not None:
                dur = now - self.closed_since
                if self.blink_min <= dur <= self.blink_max:
                    self.blinks += 1
            self.closed_since = None
            self.last_eyes_seen = now
            self.alerting = False
        else:  # no eyes found: shut eyes are often missed, so wait before resetting
            if self.last_eyes_seen is None or now - self.last_eyes_seen > self.lost_after:
                self.closed_since = None
                self.alerting = False

        closed_for = (now - self.closed_since) if self.closed_since is not None else 0.0
        if closed_for >= alert_after and not self.alerting:
            self.alerting = True
            self.alerts += 1
            newly_alerted = True

        if eye_state != "none":
            self.hist.append((now, 1 if eye_state == "closed" else 0))
        cutoff = now - self.perclos_window
        self.hist = [h for h in self.hist if h[0] >= cutoff]
        perclos = (sum(c for _, c in self.hist) / len(self.hist)) if self.hist else 0.0

        return {
            "eye_state": eye_state,
            "closed_for": closed_for,
            "alerting": self.alerting,
            "newly_alerted": newly_alerted,
            "perclos": perclos,
            "blinks": self.blinks,
            "alerts": self.alerts,
            "fps": self.fps,
        }
