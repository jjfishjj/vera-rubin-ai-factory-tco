#!/usr/bin/env python3
"""Export factory comparison CSV and reproducible JSON summary."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from models.ai_factory_economics import simulate_ai_factory  # noqa: E402
from models.common import load_scenarios  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "scenarios.json"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    args = parser.parse_args()
    scenarios = load_scenarios(args.config)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    defaults = scenarios["defaults"]
    rows = []
    for power_mw in scenarios["factory"]["standard_power_limits_mw"]:
        for generation in scenarios["factory"]["hardware_generations"]:
            rows.append(
                simulate_ai_factory(
                    generation,
                    power_mw,
                    electricity_price_usd_per_kwh=defaults["electricity_price_usd_per_kwh"],
                    pue=defaults["pue"],
                    amortization_years=defaults["hardware_amortization_years"],
                    scenarios=scenarios,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "factory_scenarios.csv", index=False)
    summary = {
        "project": scenarios["metadata"]["project"],
        "config_file": str(Path(args.config).resolve()),
        "factory_comparisons": rows,
        "assumption_policy": scenarios["metadata"]["assumption_policy"],
    }
    (output_dir / "scenario_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"Wrote {output_dir / 'factory_scenarios.csv'}")
    print(f"Wrote {output_dir / 'scenario_summary.json'}")


if __name__ == "__main__":
    main()
