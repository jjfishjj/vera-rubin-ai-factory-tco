"""Power-constrained AI Factory capacity and unit-economics model.

All throughput, capex and operating assumptions are loaded from scenarios.json.
The model does not infer tokens/s from FLOPS; throughput must be calibrated to a
measured workload and its model, context, precision, batching and latency target.
"""
from __future__ import annotations

import math
from typing import Any

from models.common import load_scenarios, require_fraction, require_positive


def simulate_ai_factory(
    generation: str,
    facility_power_mw: float,
    *,
    electricity_price_usd_per_kwh: float | None = None,
    pue: float | None = None,
    amortization_years: float | None = None,
    serving_utilization: float | None = None,
    revenue_usd_per_million_tokens: float | None = None,
    scenarios: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate rack count, output, facility energy, revenue and TCO at a power cap.

    ``facility_power_mw`` is treated as the whole-site power envelope, including
    cooling. PUE maps IT power to facility power. Rack count is integer-rounded
    down after a configurable reserve margin. Power and throughput utilization
    are separate parameters so idle/part-load effects remain visible.
    """
    cfg = scenarios or load_scenarios()
    defaults = cfg["defaults"]
    factory = cfg["factory"]
    if generation not in factory["hardware_generations"]:
        raise KeyError(f"Unknown hardware generation: {generation}")

    require_positive("facility_power_mw", facility_power_mw)
    pue = float(pue if pue is not None else defaults["pue"])
    electricity_price = float(
        electricity_price_usd_per_kwh
        if electricity_price_usd_per_kwh is not None
        else defaults["electricity_price_usd_per_kwh"]
    )
    amortization_years = float(
        amortization_years
        if amortization_years is not None
        else defaults["hardware_amortization_years"]
    )
    serving_utilization = float(
        serving_utilization
        if serving_utilization is not None
        else defaults["serving_utilization"]
    )
    revenue_rate = float(
        revenue_usd_per_million_tokens
        if revenue_usd_per_million_tokens is not None
        else defaults["revenue_usd_per_million_tokens"]
    )
    require_positive("pue", pue)
    if pue < 1:
        raise ValueError("pue must be at least 1.0")
    require_positive("amortization_years", amortization_years)
    if electricity_price < 0 or revenue_rate < 0:
        raise ValueError("electricity price and revenue rate cannot be negative")
    require_fraction("serving_utilization", serving_utilization)

    reserve_fraction = float(factory.get("reserve_fraction", defaults["reserve_fraction"]))
    power_fraction = float(factory.get("average_power_fraction", defaults["average_power_fraction"]))
    require_fraction("reserve_fraction", reserve_fraction, allow_one=False)
    require_fraction("average_power_fraction", power_fraction)

    hw = factory["hardware_generations"][generation]
    rack_kw = float(hw["it_power_kw_per_rack"])
    tokens_per_second_per_rack = float(hw["tokens_per_second_per_rack"])
    rack_capex = float(hw["capex_usd_per_rack"])
    maintenance_rate = float(hw["annual_maintenance_rate"])
    require_positive("it_power_kw_per_rack", rack_kw)
    require_positive("tokens_per_second_per_rack", tokens_per_second_per_rack)
    require_positive("capex_usd_per_rack", rack_capex)

    usable_it_mw = facility_power_mw / pue * (1.0 - reserve_fraction)
    rack_count = math.floor(usable_it_mw * 1000.0 / rack_kw)
    installed_it_kw = rack_count * rack_kw
    peak_tokens_per_second = rack_count * tokens_per_second_per_rack
    delivered_tokens_per_second = peak_tokens_per_second * serving_utilization
    tokens_per_day = delivered_tokens_per_second * defaults["hours_per_day"] * 3600.0

    # Facility-normalized throughput per watt at the modeled operating point.
    average_facility_watts = installed_it_kw * power_fraction * pue * 1000.0
    tokens_per_watt = (
        delivered_tokens_per_second / average_facility_watts
        if average_facility_watts > 0
        else 0.0
    )

    hours_per_day = float(defaults["hours_per_day"])
    days_per_year = float(defaults["days_per_year"])
    operating_it_kw = installed_it_kw * power_fraction
    it_energy_kwh_day = operating_it_kw * hours_per_day
    cooling_energy_kwh_day = it_energy_kwh_day * (pue - 1.0)
    facility_energy_kwh_day = it_energy_kwh_day + cooling_energy_kwh_day
    it_electricity_cost_day = it_energy_kwh_day * electricity_price
    cooling_electricity_cost_day = cooling_energy_kwh_day * electricity_price

    hardware_amortization_day = rack_count * rack_capex / (amortization_years * days_per_year)
    maintenance_day = rack_count * rack_capex * maintenance_rate / days_per_year
    operations_day = (
        rack_count * float(factory.get("annual_operations_usd_per_rack", 0.0)) / days_per_year
    )
    daily_tco = (
        it_electricity_cost_day
        + cooling_electricity_cost_day
        + hardware_amortization_day
        + maintenance_day
        + operations_day
    )
    cost_per_million = daily_tco / tokens_per_day * 1_000_000.0 if tokens_per_day else None
    revenue_day = tokens_per_day / 1_000_000.0 * revenue_rate

    return {
        "generation": generation,
        "facility_power_limit_mw": float(facility_power_mw),
        "pue": pue,
        "usable_it_power_mw_after_reserve": usable_it_mw,
        "rack_count": rack_count,
        "rack_it_power_kw": rack_kw,
        "installed_it_power_mw": installed_it_kw / 1000.0,
        "average_facility_power_used_mw": installed_it_kw / 1000.0 * power_fraction * pue,
        "tokens_per_second_per_rack": tokens_per_second_per_rack,
        "peak_tokens_per_second": peak_tokens_per_second,
        "delivered_tokens_per_second": delivered_tokens_per_second,
        "tokens_per_watt_facility_normalized": tokens_per_watt,
        "maximum_daily_tokens": tokens_per_day,
        "facility_energy_kwh_per_day": facility_energy_kwh_day,
        "it_energy_kwh_per_day": it_energy_kwh_day,
        "cooling_energy_kwh_per_day": cooling_energy_kwh_day,
        "it_electricity_cost_usd_per_day": it_electricity_cost_day,
        "cooling_electricity_cost_usd_per_day": cooling_electricity_cost_day,
        "hardware_amortization_usd_per_day": hardware_amortization_day,
        "maintenance_usd_per_day": maintenance_day,
        "operations_usd_per_day": operations_day,
        "total_tco_usd_per_day": daily_tco,
        "cost_usd_per_million_tokens": cost_per_million,
        "break_even_revenue_usd_per_million_tokens": cost_per_million,
        "revenue_usd_per_million_tokens": revenue_rate,
        "potential_revenue_usd_per_day": revenue_day,
        "contribution_usd_per_day": revenue_day - daily_tco,
        "assumption_status": hw.get("data_status", "unspecified"),
        "assumption_notes": hw.get("notes", ""),
    }
