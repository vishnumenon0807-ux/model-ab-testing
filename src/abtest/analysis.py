"""Turn the raw event log into a decision."""

import math

import numpy as np

from .config import Experiment
from .stats import (always_valid_p, compare, msprt_lambda, ratio_metric,
                    sample_size_per_arm, srm_p_value, variance_inflation)

MIN_EXPOSURES_PER_ARM = 200      # below this, don't report anything
MIN_EXPOSURES_GUARDRAIL = 1000   # below this, guardrails are too noisy to act on
SRM_THRESHOLD = 0.001            # strict on purpose: SRM checks run on every look
CHECKPOINT_EVERY = 1000         # exposures between sequential looks


def per_user(user_ids: np.ndarray, clicked: np.ndarray, mask: np.ndarray):
    """Clicks and impressions per user, for one arm."""
    users, inverse = np.unique(user_ids[mask], return_inverse=True)
    impressions = np.bincount(inverse)
    clicks = np.bincount(inverse, weights=clicked[mask].astype(float))
    return clicks, impressions, len(users)


def analyse(events: list[tuple], exp: Experiment, checkpoint_every: int = CHECKPOINT_EVERY) -> dict:
    control, treatment = exp.control.name, exp.treatment.name
    out = {"experiment_id": exp.id, "control": control, "treatment": treatment,
           "exposures": len(events)}

    final_alpha = exp.alpha - exp.early_stop_alpha
    required = sample_size_per_arm(exp.baseline_ctr, exp.min_detectable_lift, final_alpha,
                                   exp.power, exp.variance_inflation)
    out["sample_size"] = {"required_impressions_per_arm": required,
                          "assumed_variance_inflation": exp.variance_inflation}

    if not events:
        out["decision"] = {"status": "collecting", "reason": "No traffic yet."}
        return out

    user_ids = np.array([e[0] for e in events])
    arms = np.array([e[1] for e in events])
    latency = np.array([e[2] for e in events], dtype=float)
    error = np.array([e[3] for e in events], dtype=bool)
    clicked = np.array([e[4] for e in events], dtype=bool)
    is_c, is_t = arms == control, arms == treatment

    # Per-arm summary. CTR counts every exposure, including ones where the
    # treatment model failed and the fallback was shown (intent to treat).
    arm_stats = {}
    estimates = {}
    for name, mask in ((control, is_c), (treatment, is_t)):
        c, n, users = per_user(user_ids, clicked, mask)
        est = ratio_metric(c, n) if users else None
        estimates[name] = est
        se = math.sqrt(est.variance) if est and est.variance == est.variance else float("nan")
        arm_stats[name] = {
            "model": exp.arm(name).model,
            "users": users,
            "impressions": int(mask.sum()),
            "clicks": int(clicked[mask].sum()),
            "ctr": est.value if est else None,
            "ctr_ci": [est.value - 1.96 * se, est.value + 1.96 * se] if est else None,
            "latency_p50_ms": float(np.percentile(latency[mask], 50)) if mask.any() else None,
            "latency_p95_ms": float(np.percentile(latency[mask], 95)) if mask.any() else None,
            "error_rate": float(error[mask].mean()) if mask.any() else None,
        }
    out["arms"] = arm_stats
    n_c, n_t = int(is_c.sum()), int(is_t.sum())
    out["sample_size"]["progress"] = min(n_c, n_t) / required

    # Sample ratio mismatch, on users (the unit of randomisation).
    srm_p = srm_p_value([arm_stats[control]["users"], arm_stats[treatment]["users"]],
                        [exp.control.weight, exp.treatment.weight])
    out["srm"] = {"p_value": srm_p, "ok": srm_p >= SRM_THRESHOLD}

    if min(n_c, n_t) < MIN_EXPOSURES_PER_ARM:
        out["decision"] = {"status": "collecting",
                           "reason": f"Fewer than {MIN_EXPOSURES_PER_ARM} exposures in an arm."}
        return out

    cmp = compare(estimates[control], estimates[treatment], exp.alpha)
    out["effect"] = {"diff": cmp.diff, "diff_ci": list(cmp.diff_ci), "lift": cmp.lift,
                     "lift_ci": list(cmp.lift_ci), "z": cmp.z, "p_value": cmp.p_value}
    out["sample_size"]["observed_variance_inflation"] = variance_inflation(estimates[control])

    # The final fixed-horizon test runs once, on exactly the data collected up
    # to the moment the planned sample was reached. Looking at the dashboard
    # later doesn't change it, so it can't be "peeked" into significance.
    reached = np.minimum(np.cumsum(is_c), np.cumsum(is_t)) >= required
    if reached.any():
        cut = int(np.argmax(reached)) + 1
        fc, ft = is_c.copy(), is_t.copy()
        fc[cut:] = False
        ft[cut:] = False
        final = compare(ratio_metric(*per_user(user_ids, clicked, fc)[:2]),
                        ratio_metric(*per_user(user_ids, clicked, ft)[:2]), final_alpha)
        out["final_test"] = {"at_exposures": cut, "lift": final.lift, "lift_ci": list(final.lift_ci),
                             "p_value": final.p_value, "alpha": final_alpha,
                             "significant": final.p_value < final_alpha}

    # Sequential test at fixed checkpoints (every 1000 exposures, plus now).
    # The mSPRT stays valid however many looks there are, so the dashboard can
    # refresh as often as it likes.
    tau2 = (exp.baseline_ctr * exp.min_detectable_lift) ** 2
    cut_points = list(range(checkpoint_every, len(events), checkpoint_every)) + [len(events)]
    timeline, lambdas = [], []
    for cut in cut_points:
        sub_c, sub_t = is_c.copy(), is_t.copy()
        sub_c[cut:] = False
        sub_t[cut:] = False
        if min(sub_c.sum(), sub_t.sum()) < MIN_EXPOSURES_PER_ARM:
            continue
        ec = ratio_metric(*per_user(user_ids, clicked, sub_c)[:2])
        et = ratio_metric(*per_user(user_ids, clicked, sub_t)[:2])
        k = compare(ec, et, exp.alpha)
        lam = msprt_lambda(k.diff, ec.variance + et.variance, tau2)
        lambdas.append(lam)
        timeline.append({"exposures": int(cut), "lift": k.lift, "lift_ci": list(k.lift_ci),
                         "always_valid_p": always_valid_p(lambdas)})
    seq_p = always_valid_p(lambdas)
    out["sequential"] = {"always_valid_p": seq_p, "alpha": exp.early_stop_alpha,
                         "significant": seq_p < exp.early_stop_alpha}
    out["timeline"] = timeline

    # Guardrails: the treatment must not be meaningfully slower or flakier.
    g = exp.guardrails
    lat_c, lat_t = arm_stats[control]["latency_p95_ms"], arm_stats[treatment]["latency_p95_ms"]
    err_c, err_t = arm_stats[control]["error_rate"], arm_stats[treatment]["error_rate"]
    enough = min(n_c, n_t) >= MIN_EXPOSURES_GUARDRAIL
    checks = [
        {"name": "latency_p95_ms", "control": lat_c, "treatment": lat_t,
         "limit": f"at most +{g.max_latency_p95_increase:.0%}",
         "breached": enough and lat_t > lat_c * (1 + g.max_latency_p95_increase)},
        {"name": "error_rate", "control": err_c, "treatment": err_t,
         "limit": f"at most +{g.max_error_rate_increase:.1%} (absolute)",
         "breached": enough and (err_t - err_c) > g.max_error_rate_increase},
    ]
    out["guardrails"] = {"checks": checks, "evaluated": enough,
                         "breached": any(c["breached"] for c in checks)}

    out["decision"] = decide(out, exp)
    return out


def decide(r: dict, exp: Experiment) -> dict:
    if not r["srm"]["ok"]:
        return {"status": "invalid",
                "reason": "Sample ratio mismatch: the user split doesn't match the config. "
                          "Fix the pipeline before trusting any result."}
    if r["guardrails"]["breached"]:
        names = ", ".join(c["name"] for c in r["guardrails"]["checks"] if c["breached"])
        return {"status": "stop", "reason": f"Guardrail breached ({names}). Roll back the treatment."}
    lift = r["effect"]["lift"]
    if r["sequential"]["significant"]:
        p = r["sequential"]["always_valid_p"]
        if lift > 0:
            return {"status": "ship", "reason": f"Stopped early, treatment wins: {lift:+.1%} CTR "
                                                f"(always-valid p = {p:.4f})."}
        return {"status": "stop", "reason": f"Stopped early, treatment loses: {lift:+.1%} CTR "
                                            f"(always-valid p = {p:.4f})."}
    final = r.get("final_test")
    if final:
        if final["significant"] and final["lift"] > 0:
            return {"status": "ship", "reason": f"Planned sample reached, treatment wins: "
                                                f"{final['lift']:+.1%} CTR (p = {final['p_value']:.4f})."}
        if final["significant"]:
            return {"status": "stop", "reason": f"Planned sample reached, treatment loses: "
                                                f"{final['lift']:+.1%} CTR (p = {final['p_value']:.4f})."}
        return {"status": "no_difference",
                "reason": f"Planned sample reached with no significant difference "
                          f"(p = {final['p_value']:.3f}). Keep the control."}
    return {"status": "running",
            "reason": f"{r['sample_size']['progress']:.0%} of planned sample collected."}
