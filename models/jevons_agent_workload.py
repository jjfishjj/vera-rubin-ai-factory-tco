"""Agent workload growth, price response and budget-aware model routing."""
from __future__ import annotations

from typing import Any

from models.common import load_scenarios, require_fraction, require_positive


def simulate_jevons_agent_workload(
    *,
    agent_steps: float,
    unit_price_drop_fraction: float,
    energy_kwh_per_million_tokens: float,
    facility_power_limit_mw: float,
    electricity_price_usd_per_kwh: float | None = None,
    route_share: float | None = None,
    tokens_per_agent_step: float | None = None,
    workload_profile: str | None = None,
    scenarios: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate demand rebound and routed vs all-heavy energy use.

    A step is parameterized as a configured or trace-calibrated number of tokens.
    Price elasticity changes task volume; it does not change energy intensity.
    Routing applies a configured light-model cost/energy ratio, and can itself
    increase volume through its lower blended unit price.
    """
    cfg = scenarios or load_scenarios()
    j = cfg["jevons"]
    defaults = cfg["defaults"]
    tokens_per_agent_step = float(
        tokens_per_agent_step
        if tokens_per_agent_step is not None
        else j["tokens_per_agent_step"]
    )
    require_positive("agent_steps", agent_steps)
    require_positive("tokens_per_agent_step", tokens_per_agent_step)
    require_positive("energy_kwh_per_million_tokens", energy_kwh_per_million_tokens)
    require_positive("facility_power_limit_mw", facility_power_limit_mw)
    require_fraction("unit_price_drop_fraction", unit_price_drop_fraction, allow_one=False)
    route_share = float(route_share if route_share is not None else j["routine_task_route_share"])
    require_fraction("route_share", route_share)
    electricity_price = float(
        electricity_price_usd_per_kwh
        if electricity_price_usd_per_kwh is not None
        else defaults["electricity_price_usd_per_kwh"]
    )
    if electricity_price < 0:
        raise ValueError("electricity_price_usd_per_kwh cannot be negative")

    baseline_tokens_day = float(j["base_tasks_per_day"]) * float(j["baseline_tokens_per_task"])
    tokens_before_price_response = (
        float(j["base_tasks_per_day"])
        * float(agent_steps)
        * tokens_per_agent_step
    )
    agent_token_multiplier = tokens_before_price_response / baseline_tokens_day
    elasticity = float(j["price_elasticity"])
    baseline_price = float(j["baseline_token_price_usd_per_million"])
    heavy_price = baseline_price * (1.0 - unit_price_drop_fraction)
    light_price_ratio = float(j["light_model_price_ratio"])
    blended_price = heavy_price * (1.0 - route_share + route_share * light_price_ratio)
    heavy_demand_multiplier = ((1.0 - unit_price_drop_fraction) ** (-elasticity))
    routed_price_ratio = blended_price / baseline_price
    routed_demand_multiplier = routed_price_ratio ** (-elasticity)
    all_heavy_tokens_day = tokens_before_price_response * heavy_demand_multiplier
    routed_tokens_day = tokens_before_price_response * routed_demand_multiplier

    light_energy_ratio = float(j["light_model_energy_ratio"])
    routed_energy_ratio = 1.0 - route_share + route_share * light_energy_ratio
    all_heavy_energy_kwh_day = all_heavy_tokens_day / 1_000_000.0 * energy_kwh_per_million_tokens
    routed_energy_kwh_day = (
        routed_tokens_day / 1_000_000.0 * energy_kwh_per_million_tokens * routed_energy_ratio
    )
    baseline_energy_kwh_day = baseline_tokens_day / 1_000_000.0 * energy_kwh_per_million_tokens
    available_energy_kwh_day = facility_power_limit_mw * 1000.0 * defaults["hours_per_day"]

    def capacity_result(tokens: float, energy_kwh: float, price_per_m: float, case: str) -> dict[str, Any]:
        served_fraction = min(1.0, available_energy_kwh_day / energy_kwh) if energy_kwh > 0 else 1.0
        served_tokens = tokens * served_fraction
        served_energy = energy_kwh * served_fraction
        return {
            "case": case,
            "projected_tokens_per_day": tokens,
            "energy_kwh_per_day_unconstrained": energy_kwh,
            "required_facility_power_mw": energy_kwh / defaults["hours_per_day"] / 1000.0,
            "served_fraction_under_power_cap": served_fraction,
            "served_tokens_per_day": served_tokens,
            "unserved_tokens_per_day": max(0.0, tokens - served_tokens),
            "electricity_cost_usd_per_day": served_energy * electricity_price,
            "token_spend_usd_per_day_unconstrained": tokens / 1_000_000.0 * price_per_m,
            "served_token_spend_usd_per_day": served_tokens / 1_000_000.0 * price_per_m,
        }

    all_heavy = capacity_result(all_heavy_tokens_day, all_heavy_energy_kwh_day, heavy_price, "all_heavy")
    routed = capacity_result(routed_tokens_day, routed_energy_kwh_day, blended_price, "budget_aware_routing")
    return {
        "baseline_tokens_per_day": baseline_tokens_day,
        "tokens_per_task_multiplier_from_agent_steps": agent_token_multiplier,
        "agent_steps": float(agent_steps),
        "tokens_per_agent_step": tokens_per_agent_step,
        "workload_profile": workload_profile or "scenarios.json illustrative assumption",
        "unit_price_drop_fraction": unit_price_drop_fraction,
        "price_elasticity": elasticity,
        "baseline_energy_kwh_per_day": baseline_energy_kwh_day,
        "baseline_electricity_cost_usd_per_day": baseline_energy_kwh_day * electricity_price,
        "facility_power_limit_mw": facility_power_limit_mw,
        "route_share": route_share,
        "all_heavy": all_heavy,
        "budget_aware_routing": routed,
        "routed_vs_all_heavy_energy_change_fraction": (
            routed_energy_kwh_day / all_heavy_energy_kwh_day - 1.0
            if all_heavy_energy_kwh_day
            else 0.0
        ),
        "routed_electricity_savings_usd_per_day": (
            all_heavy["electricity_cost_usd_per_day"] - routed["electricity_cost_usd_per_day"]
        ),
        "routed_compute_spend_savings_usd_per_day": (
            all_heavy["token_spend_usd_per_day_unconstrained"]
            - routed["token_spend_usd_per_day_unconstrained"]
        ),
        "modeling_note": j.get("notes", ""),
    }
