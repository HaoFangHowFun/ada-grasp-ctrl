"""Experiment-only objective, whole-hand memory and bounded reference updates."""

from collections import deque
import numpy as np
from formula import build

WEIGHTS = dict.fromkeys("ILMN", 1.0)


def target(load: float, memory: float | None, slip: float) -> float:
    return max(5.0, 1.2 * max(abs(load), memory or 0.0) / 0.5) + slip


class Memory:
    def __init__(self, step_n: int = 2) -> None:
        self.step_n = step_n
        self.history = deque(maxlen=100)
        self.snapshot = None
        self.active = False
        self.slip = 0.0
        self.last_active = None
        self.last_raise = None
        self.events = []
        self.last = None

    def sample(self, now: float, tracks: list, load: float) -> None:
        sliding = [t for t in tracks if t.fired]
        if sliding:
            if not self.active:
                onset = now - max(t.duration for t in sliding) + 0.004
                obs = [v for t, v in self.history if onset - 0.1 - 1e-9 <= t < onset - 1e-9]
                self.snapshot = float(np.median(obs)) if obs else None
                self.events.append(
                    dict(
                        kind="confirm",
                        onset=onset,
                        time_s=now,
                        pre=self.snapshot,
                        count=len(obs),
                        missing=None if obs else "no valid non-sliding sample",
                    )
                )
            self.active = True
            self.last_active = now
        elif self.active and now - self.last_active >= 0.5 - 1e-9:
            self.active = False
            self.snapshot = None
            self.events.append(dict(kind="release", time_s=now))
        if tracks and not any(t.duration for t in tracks):
            self.history.append((now, abs(load)))

    def decision(self, now: float, tracks: list, fz: float) -> dict:
        if self.last is not None and abs(now - self.last) < 1e-9:
            return self.info
        self.last = now
        valid = [t.key for t in tracks if t.pending or t.fired]
        pending = sum(len(t.pending) for t in tracks)
        for t in tracks:
            for event in t.pending:
                event.update(seen_s=now, action_s=now)
            t.pending.clear()
        raised = bool(valid and self.slip < 20)
        if raised:
            self.slip = min(20.0, self.slip + self.step_n)
            self.last_raise = now
        if valid:
            self.events.append(
                dict(kind="raise" if raised else "capped", time_s=now, tracks=valid, merged=pending, slip=self.slip)
            )
        self.info = dict(
            memory=self.snapshot,
            memory_active=self.active,
            load_ref=max(abs(fz), self.snapshot or 0.0),
            base=target(fz, self.snapshot, 0.0),
            slip_n=self.slip,
            raised=raised,
            last_raise=self.last_raise,
            cap_hit=self.slip == 20,
            valid_events=valid,
            merged=pending,
            sliding=any(t.fired for t in tracks),
        )
        return self.info


def parts(z: dict, x: np.ndarray) -> dict:
    u, h = x[:28], x[28:]
    a = z["error"] + u
    w = z["G"] @ h
    tau = z["jn"].T @ h[::3]
    rt = (h - z["f"] - z["B"] @ (u - z["b"])).reshape(-1, 3)[:, 1:]
    return dict(
        arm=a[:6] @ z["Q"][:6, :6] @ a[:6],
        hand=a[6:] @ z["Q"][6:, 6:] @ a[6:],
        velocity=u @ z["R"] @ u,
        smooth=10 * np.sum((u - z["previous"]) ** 2),
        wrench=w @ (z["W"] * w),
        joint=0.01 * (tau @ tau),
        tangent=0.1 * np.sum(rt**2),
        grip=z["wf"] * max(0, z["floor"] - sum(h[::3])) ** 2,
    )


def problem(z: dict, group: str) -> dict:
    carry = str(z["phase"]) in ("lift", "hold")
    mask = z["contact_jac"].any(axis=0)
    z["velocity_mask"] = mask
    z["position_mask"] = np.r_[np.zeros(6, bool), mask[6:]]
    z["R"] = np.diag(np.where(mask, 100.0, 1.0))
    z["Q"] = z["Q"].copy()
    z["Q"][6:, 6:] = np.diag((~mask[6:]) * (0.01 if carry else 1.0))
    z["wf"] = WEIGHTS[group] if carry else 0.0
    assert not np.any(z["minimum"])
    kw = build(z, "S2", "soft" if carry else "=")
    Q, e, G, W, B, f, b, prev, R, jn = [z[k] for k in "Q error G W B f b previous R jn".split()]
    H = G.T @ (W[:, None] * G)
    H[::3, ::3] += 0.01 * (jn @ jn.T)

    def split(x: np.ndarray) -> tuple:
        u, h = x[:28], x[28:]
        r = h - f - B @ (u - b)
        r[::3] = 0.0
        return u, h, r, max(0.0, z["floor"] - h[::3].sum())

    def obj(x: np.ndarray) -> float:
        u, h, r, d = split(x)
        a, v = e + u, u - prev
        return float(a @ Q @ a + u @ R @ u + 10 * (v @ v) + h @ H @ h + 0.1 * (r @ r) + z["wf"] * d * d)

    def jac(x: np.ndarray) -> np.ndarray:
        u, h, r, d = split(x)
        gh = 2 * (H @ h) + 0.2 * r
        gh[::3] -= 2 * z["wf"] * d
        return np.concatenate([2 * (Q @ (e + u) + R @ u) + 20 * (u - prev) - 0.2 * (B.T @ r), gh])

    kw.update(objective=obj, jacobian=jac)
    return kw


class Recontact:
    """Track whole-digit loss at resampled control boundaries."""

    def __init__(
        self,
        required: set,
        groups: dict,
        grasp: np.ndarray,
        squeeze: np.ndarray,
        held: np.ndarray,
        ratio: float,
        limits: np.ndarray,
        enabled: bool,
        increment: float = 0.05,
        debounce: float = 0.1,
    ) -> None:
        self.groups = groups
        self.required = required
        self.h = held.copy()
        self.limits = limits
        self.enabled = enabled
        self.step = increment
        self.wait = debounce
        self.valid = ratio is not None and np.isfinite(ratio) and ratio > 0
        self.v = (squeeze - grasp) / ratio if self.valid else np.zeros_like(grasp)
        self.r = {}
        self.room = {}
        self.offset = {k: 0.0 for k in groups}
        self.lost = {}
        self.seen = {}
        self.recovered = {}
        self.last = None
        for k, j in groups.items():
            v = self.v[j]
            self.r[k] = float(v @ (held[j] - grasp[j]) / (v @ v)) if np.linalg.norm(v) > 1e-12 else None
            room = 2 - self.r[k] if self.r[k] is not None else 0.0
            for i in j:
                if abs(self.v[i]) > 1e-12:
                    bound = limits[i, int(self.v[i] > 0)]
                    room = min(room, (bound - held[i]) / self.v[i], 2 - (held[i] - grasp[i]) / self.v[i])
            self.room[k] = max(0.0, room)

    def update(self, now: float, loaded: set, q: np.ndarray, tau: np.ndarray, caps: np.ndarray) -> tuple:
        if self.last is not None and abs(self.last - now) < 1e-9:
            return self.result
        self.last = now
        ref = self.h.copy()
        rows = {}
        self.old = self.offset.copy()
        for k, j in self.groups.items():
            hit = k in loaded
            again = False
            reacquired = hit and k in self.lost
            if hit:
                self.seen[k] = now
                if reacquired:
                    self.recovered[k] = now
                self.lost.pop(k, None)
                self.offset[k] = self.old[k] = 0.0
            eligible = k in self.required and k in self.seen
            if eligible and not hit:
                again = k in self.recovered and k not in self.lost
                self.lost.setdefault(k, now)
            duration = now - self.lost.get(k, now)
            would = eligible and not hit and duration >= self.wait - 1e-9
            block = None
            r = self.r[k]
            room = self.room[k] - self.offset[k]
            if would:
                if not loaded:
                    block = "drop"
                elif not len(j):
                    block = "mapping"
                elif not self.valid:
                    block = "ratio_unresolved"
                elif r is None:
                    block = "zero_direction"
                elif room <= 1e-10:
                    block = "cap" if r + self.offset[k] >= 2 - 1e-10 else "joint_reference_cap"
                else:
                    for i in j:
                        v = self.v[i]
                        if abs(v) <= 1e-12:
                            continue
                        sign = np.sign(v)
                        if (q[i] - self.limits[i, int(v > 0)]) * sign >= -1e-10:
                            block = "joint_limit"
                        elif tau[i] * sign >= caps[i] - 1e-8:
                            block = "torque_limit"
                        if block:
                            break
            trigger = bool(self.enabled and would and not block)
            if trigger:
                self.offset[k] += min(self.step, room)
            ref[j] += self.offset[k] * self.v[j]
            rows[k] = dict(
                eligible=eligible,
                required=k in self.required,
                observed_loaded=k in self.seen,
                loaded=hit,
                last_loaded=self.seen.get(k),
                lost=k in self.lost,
                lost_s=duration,
                would_trigger=would,
                triggered=trigger,
                blocked_reason=block,
                ratio_base=r,
                ratio_cmd=r + self.offset[k] if r is not None else None,
                remaining=self.room[k] - self.offset[k],
                ref_delta=ref[j] - self.h[j],
                reacquired=reacquired,
                recovery_time=self.recovered.get(k),
                sustained=hit and now - self.recovered.get(k, now) >= 0.1 - 1e-9,
                lost_again=again,
            )
        self.result = ref, rows
        return self.result

    def commit(self, accepted: bool, u: np.ndarray) -> None:
        for k, j in self.groups.items():
            row = self.result[1][k]
            row.update(applied_delta=u[j], closing_projection=float(self.v[j] @ u[j]), accepted=accepted)
            if not accepted and row["triggered"]:
                self.offset[k] = self.old[k]
                row["blocked_reason"] = "rejected"
