import numpy as np


def get_lognormal_params(
    median: float,
    uncertainty_factor: float = 1.5,
    confidence_z: float = 1.28,
) -> tuple[float, float]:
    uncertainty_factor = max(uncertainty_factor, 1.01)
    mu = np.log(max(median, 0.01))
    p90 = max(median, 0.01) * uncertainty_factor
    sigma = (np.log(p90) - mu) / confidence_z
    return float(mu), float(sigma)


def sample_delay(rng: np.random.Generator, scenario: dict, size: int = 1) -> np.ndarray:
    mu, sigma = get_lognormal_params(
        median=float(scenario["median_delay"]),
        uncertainty_factor=float(scenario["uncertainty_factor"]),
    )
    return rng.lognormal(mean=mu, sigma=sigma, size=size)


def simulate_buffer_only(
    rng: np.random.Generator, scenarios: list[dict], n_runs: int = 20_000
) -> np.ndarray:
    probs = np.array([s["prob"] for s in scenarios], dtype=float)
    probs = probs / probs.sum()
    indices = rng.choice(len(scenarios), size=n_runs, p=probs)
    delays = np.empty(n_runs, dtype=float)
    for i, idx in enumerate(indices):
        delays[i] = sample_delay(rng, scenarios[idx], size=1)[0]
    return delays


def compute_buffer_only(
    rng: np.random.Generator, scenarios: list[dict], quantile: float = 0.98
) -> tuple[float, np.ndarray]:
    delays = simulate_buffer_only(rng, scenarios)
    return float(np.quantile(delays, quantile)), delays


def smooth_update(old_value: float, new_value: float, weight: float = 0.3) -> float:
    return (1 - weight) * old_value + weight * new_value


def update_scenario_probs(events: list[dict], part: dict, alpha: float = 1.0) -> None:
    triage = part["triage"]
    total = len(events)
    if total == 0:
        return

    counts: dict[str, int] = {}
    for event in events:
        scenario = event["scenario"]
        counts[scenario] = counts.get(scenario, 0) + 1

    for scenario in triage:
        name = scenario["name"]
        count = counts.get(name, 0)
        raw_prob = (count + alpha) / (total + alpha * len(triage))
        scenario["prob"] = smooth_update(float(scenario["prob"]), raw_prob)


def update_delay_params(
    events: list[dict], part: dict, scenario_name: str, min_samples: int = 5
) -> None:
    filtered = [e["delay_hours"] for e in events if e["scenario"] == scenario_name]
    if len(filtered) < min_samples:
        return

    delays = np.asarray(filtered, dtype=float)
    new_median = max(float(np.median(delays)), 0.01)
    p90 = float(np.quantile(delays, 0.90))
    new_uf = max(1.01, p90 / new_median)

    for scenario in part["triage"]:
        if scenario["name"] == scenario_name:
            scenario["median_delay"] = smooth_update(
                float(scenario["median_delay"]), new_median
            )
            scenario["uncertainty_factor"] = smooth_update(
                float(scenario["uncertainty_factor"]), new_uf
            )
            scenario["uncertainty_factor"] = max(1.01, scenario["uncertainty_factor"])
            return


def build_default_part() -> dict:
    return {
        "name": "thin_wall_bracket",
        "planned_time": 48.0,
        "triage": [
            {"name": "no_issue", "prob": 0.75, "median_delay": 0.01, "uncertainty_factor": 1.0},
            {"name": "minor_rework", "prob": 0.15, "median_delay": 2.0, "uncertainty_factor": 1.8},
            {"name": "major_remake", "prob": 0.10, "median_delay": 24.0, "uncertainty_factor": 1.8},
        ],
    }


def build_synthetic_events(rng: np.random.Generator) -> list[dict]:
    events: list[dict] = []
    events.extend({"scenario": "no_issue", "delay_hours": 0.0} for _ in range(35))

    minor = np.clip(rng.normal(loc=2.5, scale=0.5, size=10), 0.5, None)
    events.extend({"scenario": "minor_rework", "delay_hours": float(d)} for d in minor)

    major = np.clip(rng.normal(loc=32.0, scale=4.0, size=5), 10.0, None)
    events.extend({"scenario": "major_remake", "delay_hours": float(d)} for d in major)
    return events


def print_model(label: str, part: dict, buffer_hours: float) -> None:
    lead_time = part["planned_time"] + buffer_hours
    print(f"\n=== {label} ===")
    for scenario in part["triage"]:
        print(
            f"{scenario['name']:12s} "
            f"prob={scenario['prob']:.3f}, "
            f"median={scenario['median_delay']:.2f}h, "
            f"UF={scenario['uncertainty_factor']:.2f}"
        )
    print(f"Buffer: {buffer_hours:.1f} hrs")
    print(f"Lead time: {lead_time:.1f} hrs")


def main() -> None:
    rng = np.random.default_rng(42)
    part = build_default_part()

    buffer_before, _ = compute_buffer_only(rng, part["triage"])
    print_model("BEFORE CALIBRATION", part, buffer_before)

    events = build_synthetic_events(rng)
    update_scenario_probs(events, part)
    for scenario_name in ("no_issue", "minor_rework", "major_remake"):
        update_delay_params(events, part, scenario_name)

    buffer_after, _ = compute_buffer_only(rng, part["triage"])
    print_model("AFTER CALIBRATION", part, buffer_after)


if __name__ == "__main__":
    main()
