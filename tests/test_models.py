from __future__ import annotations

from copy import deepcopy

import pytest

from models.ai_factory_economics import simulate_ai_factory
from models.common import load_scenarios
from models.edge_cloud_distillation_tco import simulate_edge_cloud_tco
from models.jevons_agent_workload import simulate_jevons_agent_workload


@pytest.fixture
def config():
    return load_scenarios()


def test_more_power_increases_capacity(config):
    small = simulate_ai_factory("Vera Rubin", 10, scenarios=config)
    large = simulate_ai_factory("Vera Rubin", 50, scenarios=config)
    assert large["rack_count"] > small["rack_count"]
    assert large["maximum_daily_tokens"] > small["maximum_daily_tokens"]


def test_higher_pue_reduces_racks_and_throughput(config):
    efficient = simulate_ai_factory("Blackwell Ultra", 50, pue=1.1, scenarios=config)
    less_efficient = simulate_ai_factory("Blackwell Ultra", 50, pue=1.5, scenarios=config)
    assert efficient["rack_count"] >= less_efficient["rack_count"]
    assert efficient["maximum_daily_tokens"] >= less_efficient["maximum_daily_tokens"]
    assert efficient["tokens_per_watt_facility_normalized"] > less_efficient["tokens_per_watt_facility_normalized"]


def test_higher_measured_throughput_lowers_cost_per_million(config):
    baseline = simulate_ai_factory("Hopper", 10, scenarios=config)
    faster_config = deepcopy(config)
    faster_config["factory"]["hardware_generations"]["Hopper"]["tokens_per_second_per_rack"] *= 2
    faster = simulate_ai_factory("Hopper", 10, scenarios=faster_config)
    assert faster["maximum_daily_tokens"] == pytest.approx(baseline["maximum_daily_tokens"] * 2)
    assert faster["cost_usd_per_million_tokens"] < baseline["cost_usd_per_million_tokens"]


def test_invalid_pue_and_price_drop_are_rejected(config):
    with pytest.raises(ValueError):
        simulate_ai_factory("Hopper", 10, pue=0.9, scenarios=config)
    with pytest.raises(ValueError):
        simulate_jevons_agent_workload(
            agent_steps=10,
            unit_price_drop_fraction=1.0,
            energy_kwh_per_million_tokens=1.0,
            facility_power_limit_mw=10,
            scenarios=config,
        )


def test_agent_demand_increases_with_steps_and_price_response(config):
    dc = simulate_ai_factory("Vera Rubin", 10, scenarios=config)
    args = dict(
        energy_kwh_per_million_tokens=dc["facility_energy_kwh_per_day"]
        / dc["maximum_daily_tokens"]
        * 1_000_000,
        facility_power_limit_mw=10,
        unit_price_drop_fraction=0.5,
        scenarios=config,
    )
    fewer_steps = simulate_jevons_agent_workload(agent_steps=5, **args)
    more_steps = simulate_jevons_agent_workload(agent_steps=20, **args)
    assert more_steps["all_heavy"]["projected_tokens_per_day"] > fewer_steps["all_heavy"]["projected_tokens_per_day"]
    assert more_steps["all_heavy"]["electricity_cost_usd_per_day"] >= fewer_steps["all_heavy"]["electricity_cost_usd_per_day"]


def test_routing_saves_energy_at_equal_price_response_disabled(config):
    test_config = deepcopy(config)
    test_config["jevons"]["price_elasticity"] = 0.0
    result = simulate_jevons_agent_workload(
        agent_steps=10,
        unit_price_drop_fraction=0.0,
        energy_kwh_per_million_tokens=2.0,
        facility_power_limit_mw=1000,
        route_share=0.5,
        scenarios=test_config,
    )
    assert result["budget_aware_routing"]["projected_tokens_per_day"] == pytest.approx(
        result["all_heavy"]["projected_tokens_per_day"]
    )
    assert result["budget_aware_routing"]["energy_kwh_per_day_unconstrained"] < result["all_heavy"]["energy_kwh_per_day_unconstrained"]


def test_power_cap_limits_served_tokens(config):
    result = simulate_jevons_agent_workload(
        agent_steps=35,
        unit_price_drop_fraction=0.8,
        energy_kwh_per_million_tokens=10.0,
        facility_power_limit_mw=0.01,
        route_share=0.0,
        scenarios=config,
    )
    case = result["all_heavy"]
    assert case["served_fraction_under_power_cap"] < 1.0
    assert case["served_tokens_per_day"] < case["projected_tokens_per_day"]


def test_jevons_accepts_trace_calibrated_tokens_and_profile(config):
    result = simulate_jevons_agent_workload(
        agent_steps=4.5,
        tokens_per_agent_step=1000,
        workload_profile="Exgentic test harness",
        unit_price_drop_fraction=0.0,
        energy_kwh_per_million_tokens=1.0,
        facility_power_limit_mw=1000,
        scenarios=config,
    )
    assert result["agent_steps"] == pytest.approx(4.5)
    assert result["tokens_per_agent_step"] == pytest.approx(1000)
    assert result["workload_profile"] == "Exgentic test harness"
    assert result["all_heavy"]["projected_tokens_per_day"] > 0


def test_edge_cloud_energy_shares_sum_to_one_and_scale_with_fleet(config):
    one = simulate_edge_cloud_tco(fleet_devices=1000, scenarios=config)
    two = simulate_edge_cloud_tco(fleet_devices=2000, scenarios=config)
    assert one["cloud_share_of_energy"] + one["edge_share_of_energy"] == pytest.approx(1.0)
    assert two["edge_inference_tokens_per_year"] == pytest.approx(one["edge_inference_tokens_per_year"] * 2)
    assert two["total_tco_usd_per_year"] > one["total_tco_usd_per_year"]
