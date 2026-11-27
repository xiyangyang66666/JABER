# -*- coding: utf-8 -*-
"""Run a compact K=2 Joint-vs-Factorized horizon sensitivity diagnostic."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

from src.marginal import FactorizedMemoryK2
from src.joint import KEYS, joint_prior, make_config

HORIZONS = (1, 2, 3, 4, 5, 6)
B0S = (0.50, 0.60, 0.70)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_endpoint() -> dict[tuple[float, str], dict]:
    path = HERE / "reference" / "horizon6.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (float(row["b0"]), row["method"]): row
        for row in rows
        if row["scenario"] == "dual_channel_alias" and row["profile"] == "risk_sensitive"
    }


def main() -> None:
    protocol_hash = hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
    endpoint = load_endpoint()
    metrics: list[dict] = []
    contrasts: list[dict] = []
    checks = {
        "failures": [],
        "protocol_sha256": protocol_hash,
        "max_leaf_mass_error": 0.0,
        "max_p0_reconstruction_error": 0.0,
        "max_joint_minus_factorized_p0": -math.inf,
        "max_no_bias_abs_diff": 0.0,
        "max_h6_endpoint_abs_diff": 0.0,
    }

    for horizon in HORIZONS:
        for b0 in B0S:
            config = replace(make_config("dual_channel_alias", "risk_sensitive", b0), Tmax=horizon)
            engine = FactorizedMemoryK2(config)
            p0 = joint_prior(b0, config.rho)
            q0 = (b0, config.rho[0], config.rho[1])
            joint = engine.evaluate("JABER-K2-Joint-FH")
            factor = engine.evaluate_factor()
            divergence = engine.divergence_joint_factor()
            actions = {
                "JABER-K2-Joint-FH": engine.jfh(p0, 0.0, horizon, 1)[1],
                "K2-Factorized-Memory-FH": engine.ffh(q0, 0.0, horizon, 1)[1],
            }
            for method, result in (("JABER-K2-Joint-FH", joint), ("K2-Factorized-Memory-FH", factor)):
                metrics.append({"scenario": "dual_channel_alias", "profile": "risk_sensitive", "horizon": horizon, "b0": b0, "method": method, "initial_action": actions[method], **result})
                checks["max_leaf_mass_error"] = max(checks["max_leaf_mass_error"], abs(result["leaf_probability"] - 1.0))
                reconstructed = result["action_cost"] + config.cerr * result["resolved_error_rate"] + config.cU * result["unresolved_rate"]
                checks["max_p0_reconstruction_error"] = max(checks["max_p0_reconstruction_error"], abs(result["p0_loss"] - reconstructed))
                if horizon == 6:
                    frozen = endpoint[(b0, method)]
                    for key in KEYS:
                        checks["max_h6_endpoint_abs_diff"] = max(checks["max_h6_endpoint_abs_diff"], abs(result[key] - float(frozen[key])))
            delta = joint["p0_loss"] - factor["p0_loss"]
            checks["max_joint_minus_factorized_p0"] = max(checks["max_joint_minus_factorized_p0"], delta)
            contrasts.append(
                {
                    "horizon": horizon,
                    "b0": b0,
                    "joint_p0": joint["p0_loss"],
                    "factorized_p0": factor["p0_loss"],
                    "delta_p0_joint_minus_factorized": delta,
                    "joint_relative_gain_pct": 100.0 * (factor["p0_loss"] - joint["p0_loss"]) / factor["p0_loss"],
                    "delta_false_accept": joint["false_accept_rate"] - factor["false_accept_rate"],
                    "delta_unresolved": joint["unresolved_rate"] - factor["unresolved_rate"],
                    "delta_action_cost": joint["action_cost"] - factor["action_cost"],
                    "joint_continuing_steps": joint["continuing_steps"],
                    "factorized_continuing_steps": factor["continuing_steps"],
                    "policy_divergence_probability": divergence,
                    "joint_initial_action": actions["JABER-K2-Joint-FH"],
                    "factorized_initial_action": actions["K2-Factorized-Memory-FH"],
                }
            )

        control = replace(make_config("no_bias", "risk_sensitive", 0.60), Tmax=horizon)
        control_engine = FactorizedMemoryK2(control)
        cj = control_engine.evaluate("JABER-K2-Joint-FH")
        cf = control_engine.evaluate_factor()
        checks["max_no_bias_abs_diff"] = max(checks["max_no_bias_abs_diff"], *(abs(cj[key] - cf[key]) for key in KEYS))

    if checks["max_leaf_mass_error"] > 1e-10:
        checks["failures"].append("leaf_mass")
    if checks["max_p0_reconstruction_error"] > 1e-10:
        checks["failures"].append("p0_reconstruction")
    if checks["max_joint_minus_factorized_p0"] > 1e-10:
        checks["failures"].append("joint_dominance")
    if checks["max_no_bias_abs_diff"] > 1e-10:
        checks["failures"].append("no_bias_equality")
    if checks["max_h6_endpoint_abs_diff"] > 1e-10:
        checks["failures"].append("h6_endpoint_reproduction")

    by_horizon = []
    for horizon in HORIZONS:
        group = [row for row in contrasts if row["horizon"] == horizon]
        by_horizon.append(
            {
                "horizon": horizon,
                "positive_p0_cells": sum(row["delta_p0_joint_minus_factorized"] < -1e-12 for row in group),
                "safety_aligned_cells": sum(row["delta_p0_joint_minus_factorized"] < -1e-12 and row["delta_false_accept"] <= 1e-12 for row in group),
                "mean_joint_relative_gain_pct": sum(row["joint_relative_gain_pct"] for row in group) / len(group),
                "mean_delta_p0": sum(row["delta_p0_joint_minus_factorized"] for row in group) / len(group),
                "mean_delta_false_accept": sum(row["delta_false_accept"] for row in group) / len(group),
                "mean_policy_divergence_probability": sum(row["policy_divergence_probability"] for row in group) / len(group),
            }
        )
    summary = {
        "protocol_sha256": protocol_hash,
        "checks": checks,
        "by_horizon": by_horizon,
        "boundary": "matched K=2 synthetic horizon diagnostic; fixed Cmax=8 and risk-sensitive loss",
    }
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "contrasts.csv", contrasts)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("Steps    JABER    Marginal-Projection    Relative reduction")
    for row in by_horizon:
        h = row["horizon"]
        group = [cell for cell in contrasts if cell["horizon"] == h]
        joint_loss = sum(cell["joint_p0"] for cell in group) / len(group)
        marginal_loss = sum(cell["factorized_p0"] for cell in group) / len(group)
        print(f"{h:>5} {joint_loss:>8.3f} {marginal_loss:>22.3f} {row['mean_joint_relative_gain_pct']:>20.2f}%")
    if checks["failures"]:
        raise SystemExit("Failed checks: " + ", ".join(checks["failures"]))
    print("All checks passed. Full results: results/")


if __name__ == "__main__":
    main()
