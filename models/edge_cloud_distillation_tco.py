"""Cloud teacher/distillation/RL evaluation and edge inference annual TCO."""
from __future__ import annotations

from typing import Any

from models.common import load_scenarios, require_positive

JOULES_PER_KWH = 3_600_000.0


def simulate_edge_cloud_tco(
    *,
    fleet_devices: int,
    electricity_price_usd_per_kwh: float | None = None,
    scenarios: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Model cloud model-building work and edge inference across a device fleet.

    Cloud compute platform cost is configured exclusive of electricity. The edge
    side includes annualized device capex, operations, inference energy, and
    continuously-on idle power. The units and assumptions are intentionally
    exposed for replacement with measured fleet and silicon telemetry.
    """
    cfg = scenarios or load_scenarios()
    ec = cfg["edge_cloud"]
    require_positive("fleet_devices", float(fleet_devices))
    if int(fleet_devices) != fleet_devices:
        raise ValueError("fleet_devices must be an integer")
    fleet_devices = int(fleet_devices)
    electricity_price = float(
        electricity_price_usd_per_kwh
        if electricity_price_usd_per_kwh is not None
        else ec["electricity_price_usd_per_kwh"]
    )
    if electricity_price < 0:
        raise ValueError("electricity price cannot be negative")

    days = float(ec["days_per_year"])
    cloud_training_tokens = float(ec["cloud_base_training_tokens_per_year"])
    synthetic_tokens = fleet_devices * float(ec["synthetic_label_tokens_per_device_per_year"])
    rl_tokens = fleet_devices * float(ec["rl_evaluation_tokens_per_device_per_year"])
    cloud_tokens = cloud_training_tokens + synthetic_tokens + rl_tokens
    cloud_it_energy = cloud_tokens * float(ec["cloud_joules_per_token"]) / JOULES_PER_KWH
    cloud_facility_energy = cloud_it_energy * float(ec["cloud_pue"])
    cloud_electricity_cost = cloud_facility_energy * electricity_price
    cloud_platform_cost = cloud_tokens / 1_000_000.0 * float(
        ec["cloud_platform_usd_per_million_tokens_ex_energy"]
    )
    fixed_cloud_model_ops = float(ec["cloud_fixed_model_ops_usd_per_year"])

    edge_tokens = (
        fleet_devices
        * float(ec["requests_per_device_per_day"])
        * days
        * float(ec["tokens_per_request"])
    )
    edge_inference_energy = edge_tokens * float(ec["edge_inference_joules_per_token"]) / JOULES_PER_KWH
    edge_idle_energy = (
        fleet_devices
        * float(ec["edge_idle_power_w_per_device"])
        * 24.0
        * days
        / 1000.0
    )
    edge_total_energy = edge_inference_energy + edge_idle_energy
    edge_electricity_cost = edge_total_energy * electricity_price
    edge_capex_annualized = (
        fleet_devices
        * float(ec["edge_device_capex_usd"])
        / float(ec["edge_amortization_years"])
    )
    edge_operations = fleet_devices * float(ec["edge_operations_usd_per_device_year"])

    cloud_tco = cloud_electricity_cost + cloud_platform_cost + fixed_cloud_model_ops
    edge_tco = edge_electricity_cost + edge_capex_annualized + edge_operations
    total_energy = cloud_facility_energy + edge_total_energy
    total_tco = cloud_tco + edge_tco

    return {
        "fleet_devices": fleet_devices,
        "cloud_training_tokens_per_year": cloud_training_tokens,
        "cloud_synthetic_label_tokens_per_year": synthetic_tokens,
        "cloud_rl_evaluation_tokens_per_year": rl_tokens,
        "cloud_total_tokens_per_year": cloud_tokens,
        "edge_inference_tokens_per_year": edge_tokens,
        "cloud_it_energy_kwh_per_year": cloud_it_energy,
        "cloud_facility_energy_kwh_per_year": cloud_facility_energy,
        "edge_inference_energy_kwh_per_year": edge_inference_energy,
        "edge_idle_energy_kwh_per_year": edge_idle_energy,
        "edge_total_energy_kwh_per_year": edge_total_energy,
        "total_energy_kwh_per_year": total_energy,
        "cloud_share_of_energy": cloud_facility_energy / total_energy if total_energy else 0.0,
        "edge_share_of_energy": edge_total_energy / total_energy if total_energy else 0.0,
        "cloud_electricity_usd_per_year": cloud_electricity_cost,
        "cloud_platform_usd_per_year_ex_energy": cloud_platform_cost,
        "cloud_model_operations_usd_per_year": fixed_cloud_model_ops,
        "cloud_tco_usd_per_year": cloud_tco,
        "edge_electricity_usd_per_year": edge_electricity_cost,
        "edge_device_amortization_usd_per_year": edge_capex_annualized,
        "edge_operations_usd_per_year": edge_operations,
        "edge_tco_usd_per_year": edge_tco,
        "total_tco_usd_per_year": total_tco,
        "total_tco_usd_per_device_year": total_tco / fleet_devices if fleet_devices else 0.0,
        "assumption_note": ec.get("notes", ""),
    }
