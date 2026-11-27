"""Planning with projection onto the product of the posterior marginals."""
from __future__ import annotations

from functools import lru_cache

from .joint import ExactK2, XI, add, bval, joint_prior, state_index, xi_probability, zero


class FactorizedMemoryK2(ExactK2):
    """Exact one-step update followed by mean-field projection."""

    def __init__(self, config):
        super().__init__(config)
        self.ffh = lru_cache(None)(self._ffh)

    @staticmethod
    def factor_joint(q: tuple[float, float, float]) -> tuple[float, ...]:
        b, rho1, rho2 = q
        return joint_prior(b, (rho1, rho2))

    @staticmethod
    def project(p: tuple[float, ...]) -> tuple[float, float, float]:
        b = bval(p)
        rho1 = sum(p[state_index(z, xi)] for z in (0, 1) for xi in XI if xi[0])
        rho2 = sum(p[state_index(z, xi)] for z in (0, 1) for xi in XI if xi[1])
        return b, rho1, rho2

    def pred_factor(self, q: tuple[float, float, float], e: int, action: str, cue: int) -> float:
        return self.pred_joint(self.factor_joint(q), e, action, cue)

    def update_factor(self, q: tuple[float, float, float], e: int, action: str, cue: int) -> tuple[float, float, float]:
        updated_joint = self.update_joint(self.factor_joint(q), e, action, cue)
        return self.project(updated_joint)

    def term_factor(self, q: tuple[float, float, float], cue: int) -> dict[str, float]:
        return self.term_joint(self.factor_joint(q), cue)

    def _ffh(self, q: tuple[float, float, float], spent: float, h: int, cue: int):
        values = self.term_factor(q, cue)
        if h:
            for action in ("I", "R"):
                if spent + self.cost(action) <= self.c.Cmax:
                    values[action] = self.cost(action) + sum(
                        self.pred_factor(q, e, action, cue)
                        * self.ffh(
                            self.update_factor(q, e, action, cue),
                            spent + self.cost(action),
                            h - 1,
                            self.cue_next(cue, action, e),
                        )[0]
                        for e in (1, -1)
                    )
        return self.choose(values)

    def evaluate_factor(self) -> dict[str, float]:
        out = zero()
        q0 = (self.c.b0, self.c.rho[0], self.c.rho[1])
        for z in (0, 1):
            for xi in XI:
                weight = (self.c.b0 if z else 1.0 - self.c.b0) * xi_probability(xi, self.c.rho)
                out = add(out, self._eval_factor(z, xi, q0, 0.0, 0, 1, 0.0), weight)
        return out

    def _eval_factor(
        self,
        z: int,
        xi: tuple[int, int],
        q: tuple[float, float, float],
        spent: float,
        t: int,
        cue: int,
        accrued: float,
    ) -> dict[str, float]:
        action = self.ffh(q, spent, self.c.Tmax - t, cue)[1]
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
            child = self._eval_factor(
                self.z_next(z, action, e),
                xi,
                self.update_factor(q, e, action, cue),
                spent + self.cost(action),
                t + 1,
                self.cue_next(cue, action, e),
                accrued + self.cost(action),
            )
            child[f"count_{action}"] += 1.0
            child["continuing_steps"] += 1.0
            out = add(out, child, probability)
        return out

    def divergence_joint_factor(self) -> float:
        q0 = (self.c.b0, self.c.rho[0], self.c.rho[1])
        p0 = joint_prior(self.c.b0, self.c.rho)

        def rec(z, xi, p, q, spent, t, cue):
            action_joint = self.jfh(p, spent, self.c.Tmax - t, cue)[1]
            action_factor = self.ffh(q, spent, self.c.Tmax - t, cue)[1]
            if action_joint != action_factor:
                return 1.0
            if action_joint not in ("I", "R"):
                return 0.0
            return sum(
                self.like(e, z, xi, action_joint, cue, truth=True)
                * rec(
                    self.z_next(z, action_joint, e),
                    xi,
                    self.update_joint(p, e, action_joint, cue),
                    self.update_factor(q, e, action_joint, cue),
                    spent + self.cost(action_joint),
                    t + 1,
                    self.cue_next(cue, action_joint, e),
                )
                for e in (1, -1)
            )

        return sum(
            (self.c.b0 if z else 1.0 - self.c.b0)
            * xi_probability(xi, self.c.rho)
            * rec(z, xi, p0, q0, 0.0, 0, 1)
            for z in (0, 1)
            for xi in XI
        )
