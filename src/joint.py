"""Exact planning and evaluation for the two-bias synthetic model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import product


XI = tuple(product((0, 1), repeat=2))
METHODS = ("JABER-K2-Joint-FH", "JABER-K2-Joint-1step", "K2-MB-CI-FH", "CI-BU-FH", "Oracle-Xi-K2-FH")
PROFILES = {"original": (20.0, 10.0), "risk_sensitive": (80.0, 20.0)}
B0S = (0.50, 0.60, 0.70)
TIE = {"U": 0, "A": 1, "D": 2, "I": 3, "R": 4}
BASE_CUES = (1, -1)
SCENARIOS = {
    "no_bias": {
        "rho": (0.0, 0.0), "I": (0.0, 0.0), "R": (0.0, 0.0), "D": (0.0, 0.0), "true_scale": 1.0,
    },
    "ordinary": {
        "rho": (0.20, 0.20), "I": (0.5, 0.4), "R": (0.4, 0.5), "D": (0.05, 0.05), "true_scale": 1.0,
    },
    "dual_channel_alias": {
        "rho": (0.25, 0.25), "I": (2.0, 0.8), "R": (0.8, 2.4), "D": (0.1, 0.1), "true_scale": 1.0,
    },
    "coupling_misspec": {
        "rho": (0.25, 0.25), "I": (2.0, 0.8), "R": (0.8, 2.4), "D": (0.1, 0.1), "true_scale": 1.2,
    },
}
KEYS = (
    "leaf_probability", "p0_loss", "action_cost", "resolved_error_rate", "false_accept_rate",
    "unresolved_rate", "count_A", "count_I", "count_R", "count_D", "count_U", "continuing_steps",
)


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def state_index(z: int, xi: tuple[int, int]) -> int:
    return 4 * z + 2 * xi[0] + xi[1]


def xi_probability(xi: tuple[int, int], rho: tuple[float, float]) -> float:
    return math.prod(r if bit else 1.0 - r for bit, r in zip(xi, rho))


def joint_prior(b: float, rho: tuple[float, float]) -> tuple[float, ...]:
    return tuple((b if z else 1.0 - b) * xi_probability(xi, rho) for z in (0, 1) for xi in XI)


def bval(p: tuple[float, ...]) -> float:
    return sum(p[state_index(1, xi)] for xi in XI)


def zero() -> dict[str, float]:
    return {key: 0.0 for key in KEYS}


def add(left: dict[str, float], right: dict[str, float], weight: float = 1.0) -> dict[str, float]:
    return {key: left[key] + weight * right[key] for key in KEYS}


@dataclass(frozen=True)
class Config:
    scenario: str
    profile: str
    b0: float
    rho: tuple[float, float]
    dI: tuple[float, float]
    dR: tuple[float, float]
    dD: tuple[float, float]
    true_scale: float
    cerr: float
    cU: float
    wI: float = 1.0
    wR: float = 1.2
    wD: float = 1.8
    cI: float = 1.0
    cR: float = 3.0
    cD: float = 8.0
    Cmax: float = 8.0
    Tmax: int = 6
    tolerance: float = 1e-12


def make_config(scenario: str, profile: str, b0: float) -> Config:
    setting = SCENARIOS[scenario]
    cerr, cU = PROFILES[profile]
    return Config(
        scenario, profile, b0, setting["rho"], setting["I"], setting["R"], setting["D"],
        setting["true_scale"], cerr, cU,
    )


class ExactK2:
    def __init__(self, config: Config):
        self.c = config
        self.jfh = lru_cache(None)(self._jfh)
        self.mbfh = lru_cache(None)(self._mbfh)
        self.cifh = lru_cache(None)(self._cifh)
        self.ofh = lru_cache(None)(self._ofh)

    def weight(self, action: str) -> float:
        return {"I": self.c.wI, "R": self.c.wR, "D": self.c.wD}[action]

    def cost(self, action: str) -> float:
        return {"I": self.c.cI, "R": self.c.cR, "D": self.c.cD}[action]

    def couplings(self, action: str, truth: bool = False) -> tuple[float, float]:
        values = {"I": self.c.dI, "R": self.c.dR, "D": self.c.dD}[action]
        scale = self.c.true_scale if truth and action in ("I", "R") else 1.0
        return tuple(scale * value for value in values)

    def shift(self, xi: tuple[int, int], action: str, cue: int, truth: bool = False) -> float:
        deps = self.couplings(action, truth)
        return sum(dep * bit * direction * cue for dep, bit, direction in zip(deps, xi, BASE_CUES))

    def like(self, e: int, z: int, xi: tuple[int, int], action: str, cue: int, truth: bool = False) -> float:
        return sig(e * ((2 * z - 1) * self.weight(action) + self.shift(xi, action, cue, truth)))

    @staticmethod
    def cue_next(cue: int, action: str, e: int) -> int:
        return -cue if action == "R" and e == -1 else cue

    @staticmethod
    def z_next(z: int, action: str, e: int) -> int:
        return 1 - z if action == "R" and e == -1 else z

    def choose(self, values: dict[str, float]) -> tuple[float, str, float, bool]:
        ordered = sorted(values, key=lambda action: (values[action], TIE[action]))
        margin = values[ordered[1]] - values[ordered[0]] if len(ordered) > 1 else math.inf
        return values[ordered[0]], ordered[0], margin, margin <= self.c.tolerance

    # Exact joint posterior -------------------------------------------------
    def pred_joint(self, p: tuple[float, ...], e: int, action: str, cue: int) -> float:
        return sum(p[state_index(z, xi)] * self.like(e, z, xi, action, cue) for z in (0, 1) for xi in XI)

    def update_joint(self, p: tuple[float, ...], e: int, action: str, cue: int) -> tuple[float, ...]:
        raw = [p[state_index(z, xi)] * self.like(e, z, xi, action, cue) for z in (0, 1) for xi in XI]
        total = sum(raw)
        normalized = tuple(value / total for value in raw)
        if action == "R" and e == -1:
            return tuple(normalized[state_index(1 - z, xi)] for z in (0, 1) for xi in XI)
        return normalized

    def term_joint(self, p: tuple[float, ...], cue: int) -> dict[str, float]:
        alpha = sum(
            p[state_index(z, xi)] * self.like(1 if z else -1, z, xi, "D", cue)
            for z in (0, 1) for xi in XI
        )
        return {"A": self.c.cerr * (1.0 - bval(p)), "D": self.c.cD + self.c.cerr * (1.0 - alpha), "U": self.c.cU}

    def _jfh(self, p: tuple[float, ...], spent: float, h: int, cue: int):
        values = self.term_joint(p, cue)
        if h:
            for action in ("I", "R"):
                if spent + self.cost(action) <= self.c.Cmax:
                    values[action] = self.cost(action) + sum(
                        self.pred_joint(p, e, action, cue)
                        * self.jfh(
                            self.update_joint(p, e, action, cue), spent + self.cost(action), h - 1,
                            self.cue_next(cue, action, e),
                        )[0]
                        for e in (1, -1)
                    )
        return self.choose(values)

    def joint_one(self, p: tuple[float, ...], spent: float, h: int, cue: int):
        values = self.term_joint(p, cue)
        if h:
            for action in ("I", "R"):
                if spent + self.cost(action) <= self.c.Cmax:
                    values[action] = self.cost(action) + sum(
                        self.pred_joint(p, e, action, cue)
                        * self.choose(self.term_joint(self.update_joint(p, e, action, cue), self.cue_next(cue, action, e)))[0]
                        for e in (1, -1)
                    )
        return self.choose(values)

    # Memoryless marginal and bias-unaware scalar beliefs ------------------
    def scalar_like(self, e: int, z: int, action: str, cue: int, mixed: bool) -> float:
        if not mixed:
            return sig(e * (2 * z - 1) * self.weight(action))
        return sum(xi_probability(xi, self.c.rho) * self.like(e, z, xi, action, cue) for xi in XI)

    def pred_scalar(self, b: float, e: int, action: str, cue: int, mixed: bool) -> float:
        return b * self.scalar_like(e, 1, action, cue, mixed) + (1.0 - b) * self.scalar_like(e, 0, action, cue, mixed)

    def update_scalar(self, b: float, e: int, action: str, cue: int, mixed: bool) -> float:
        l1 = self.scalar_like(e, 1, action, cue, mixed)
        l0 = self.scalar_like(e, 0, action, cue, mixed)
        updated = b * l1 / (b * l1 + (1.0 - b) * l0)
        return 1.0 - updated if action == "R" and e == -1 else updated

    def term_scalar(self, b: float, cue: int, mixed: bool) -> dict[str, float]:
        if mixed:
            alpha = sum(
                xi_probability(xi, self.c.rho)
                * (b * self.like(1, 1, xi, "D", cue) + (1.0 - b) * self.like(-1, 0, xi, "D", cue))
                for xi in XI
            )
        else:
            alpha = sig(self.c.wD)
        return {"A": self.c.cerr * (1.0 - b), "D": self.c.cD + self.c.cerr * (1.0 - alpha), "U": self.c.cU}

    def _scalar_fh(self, b: float, spent: float, h: int, cue: int, mixed: bool):
        values = self.term_scalar(b, cue, mixed)
        if h:
            for action in ("I", "R"):
                if spent + self.cost(action) <= self.c.Cmax:
                    values[action] = self.cost(action) + sum(
                        self.pred_scalar(b, e, action, cue, mixed)
                        * self._scalar_fh(
                            self.update_scalar(b, e, action, cue, mixed), spent + self.cost(action), h - 1,
                            self.cue_next(cue, action, e), mixed,
                        )[0]
                        for e in (1, -1)
                    )
        return self.choose(values)

    def _mbfh(self, b: float, spent: float, h: int, cue: int):
        return self._scalar_fh(b, spent, h, cue, True)

    def _cifh(self, b: float, spent: float, h: int, cue: int):
        return self._scalar_fh(b, spent, h, cue, False)

    # Oracle observes both xi bits, but not z -------------------------------
    def pred_oracle(self, b: float, xi: tuple[int, int], e: int, action: str, cue: int) -> float:
        return b * self.like(e, 1, xi, action, cue) + (1.0 - b) * self.like(e, 0, xi, action, cue)

    def update_oracle(self, b: float, xi: tuple[int, int], e: int, action: str, cue: int) -> float:
        l1 = self.like(e, 1, xi, action, cue)
        l0 = self.like(e, 0, xi, action, cue)
        updated = b * l1 / (b * l1 + (1.0 - b) * l0)
        return 1.0 - updated if action == "R" and e == -1 else updated

    def term_oracle(self, b: float, xi: tuple[int, int], cue: int) -> dict[str, float]:
        alpha = b * self.like(1, 1, xi, "D", cue) + (1.0 - b) * self.like(-1, 0, xi, "D", cue)
        return {"A": self.c.cerr * (1.0 - b), "D": self.c.cD + self.c.cerr * (1.0 - alpha), "U": self.c.cU}

    def _ofh(self, b: float, xi: tuple[int, int], spent: float, h: int, cue: int):
        values = self.term_oracle(b, xi, cue)
        if h:
            for action in ("I", "R"):
                if spent + self.cost(action) <= self.c.Cmax:
                    values[action] = self.cost(action) + sum(
                        self.pred_oracle(b, xi, e, action, cue)
                        * self.ofh(
                            self.update_oracle(b, xi, e, action, cue), xi, spent + self.cost(action), h - 1,
                            self.cue_next(cue, action, e),
                        )[0]
                        for e in (1, -1)
                    )
        return self.choose(values)

    def decision(self, method: str, p: tuple[float, ...], b: float, xi: tuple[int, int], spent: float, t: int, cue: int):
        h = self.c.Tmax - t
        if method == "JABER-K2-Joint-FH":
            return self.jfh(p, spent, h, cue)
        if method == "JABER-K2-Joint-1step":
            return self.joint_one(p, spent, h, cue)
        if method == "K2-MB-CI-FH":
            return self.mbfh(b, spent, h, cue)
        if method == "CI-BU-FH":
            return self.cifh(b, spent, h, cue)
        if method == "Oracle-Xi-K2-FH":
            return self.ofh(b, xi, spent, h, cue)
        raise ValueError(method)

    def evaluate(self, method: str) -> dict[str, float]:
        out = zero()
        p0 = joint_prior(self.c.b0, self.c.rho)
        for z in (0, 1):
            for xi in XI:
                weight = (self.c.b0 if z else 1.0 - self.c.b0) * xi_probability(xi, self.c.rho)
                out = add(out, self._eval(method, z, xi, p0, self.c.b0, 0.0, 0, 1, 0.0), weight)
        return out

    def _eval(
        self, method: str, z: int, xi: tuple[int, int], p: tuple[float, ...], b: float,
        spent: float, t: int, cue: int, accrued: float,
    ) -> dict[str, float]:
        action = self.decision(method, p, b, xi, spent, t, cue)[1]
        if action in ("A", "U"):
            result = zero()
            result["leaf_probability"] = 1.0
            result[f"count_{action}"] = 1.0
            result["resolved_error_rate"] = float(action == "A" and not z)
            result["false_accept_rate"] = result["resolved_error_rate"]
            result["unresolved_rate"] = float(action == "U")
            result["action_cost"] = accrued
            result["p0_loss"] = accrued + self.c.cerr * result["resolved_error_rate"] + self.c.cU * result["unresolved_rate"]
            return result
        if action == "D":
            out = zero()
            for e in (1, -1):
                probability = self.like(e, z, xi, action, cue, truth=True)
                result = zero()
                result["leaf_probability"] = 1.0
                result["count_D"] = 1.0
                result["action_cost"] = accrued + self.cost(action)
                result["resolved_error_rate"] = float((e == 1) != bool(z))
                result["p0_loss"] = result["action_cost"] + self.c.cerr * result["resolved_error_rate"]
                out = add(out, result, probability)
            return out

        out = zero()
        for e in (1, -1):
            probability = self.like(e, z, xi, action, cue, truth=True)
            if method == "Oracle-Xi-K2-FH":
                next_b = self.update_oracle(b, xi, e, action, cue)
            else:
                next_b = self.update_scalar(b, e, action, cue, method != "CI-BU-FH")
            child = self._eval(
                method, self.z_next(z, action, e), xi, self.update_joint(p, e, action, cue), next_b,
                spent + self.cost(action), t + 1, self.cue_next(cue, action, e), accrued + self.cost(action),
            )
            child[f"count_{action}"] += 1.0
            child["continuing_steps"] += 1.0
            out = add(out, child, probability)
        return out

    def divergence(self, left: str, right: str) -> float:
        def next_scalar(method: str, b: float, e: int, action: str, cue: int) -> float:
            return self.update_scalar(b, e, action, cue, method != "CI-BU-FH")

        def rec(z, xi, p, bl, br, spent, t, cue):
            left_action = self.decision(left, p, bl, xi, spent, t, cue)[1]
            right_action = self.decision(right, p, br, xi, spent, t, cue)[1]
            if left_action != right_action:
                return 1.0
            if left_action not in ("I", "R"):
                return 0.0
            return sum(
                self.like(e, z, xi, left_action, cue, truth=True)
                * rec(
                    self.z_next(z, left_action, e), xi, self.update_joint(p, e, left_action, cue),
                    next_scalar(left, bl, e, left_action, cue), next_scalar(right, br, e, left_action, cue),
                    spent + self.cost(left_action), t + 1, self.cue_next(cue, left_action, e),
                )
                for e in (1, -1)
            )

        p0 = joint_prior(self.c.b0, self.c.rho)
        return sum(
            (self.c.b0 if z else 1.0 - self.c.b0) * xi_probability(xi, self.c.rho)
            * rec(z, xi, p0, self.c.b0, self.c.b0, 0.0, 0, 1)
            for z in (0, 1) for xi in XI
        )
