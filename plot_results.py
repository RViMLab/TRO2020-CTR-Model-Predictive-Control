"""Plot the output of the C++ simulator (cpp/build/ctr_simulate).

    python plot_results.py results/cpp
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from ctr import CTRModel, paper_tubes
from ctr.plotting import ORDER, load_csv, plot_scenario, plot_summary


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/cpp")
    metrics_path = outdir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    runs = defaultdict(dict)
    for f in sorted(outdir.glob("*.csv")):
        scenario, ctrl = f.stem.rsplit("_", 1)
        log = load_csv(f)
        log["status"] = metrics.get(scenario, {}).get(ctrl, {}).get("status", "")
        runs[scenario][ctrl] = log
    model = CTRModel(paper_tubes())
    for scenario, logs in runs.items():
        print(f"wrote {plot_scenario(scenario, logs, model, outdir)}")
    print(f"wrote {plot_summary(runs, outdir)}")

    if metrics:
        print(f"\n{'trajectory':12s} {'controller':10s} {'RMSE [mm]':>10s} {'max [mm]':>9s}  status")
        for s, cs in metrics.items():
            for c in ORDER:
                if c in cs:
                    v = cs[c]
                    print(f"{s:12s} {c:10s} {v['rmse_mm']:10.3f} {v['max_error_mm']:9.2f}  {v['status']}")


if __name__ == "__main__":
    main()
