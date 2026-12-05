import csv
import json
import random
import statistics
import sys
from pathlib import Path

from test_random import (
    generate_random_car_traffic,
    run_fixed_time,
    run_trained_ai,
)

BASE_DIR = Path(__file__).resolve().parent
JSON_OUT = BASE_DIR / "benchmark_20seeds_1hr.json"
CSV_OUT = BASE_DIR / "benchmark_20seeds_1hr.csv"
HTML_OUT = BASE_DIR / "tabel_20_seed.html"


def run_benchmark(num_runs=20):
    seeds = random.sample(range(1, 10000), num_runs)
    fixed_delays = []
    ai_delays = []
    improvements = []
    run_records = []

    print(f"Running {num_runs} randomized 1-hour (3,600s) traffic tests...\n")

    for i, seed in enumerate(seeds, start=1):
        print(f"=== Test {i:02d}/{num_runs} (Seed #{seed}) ===")
        avg_probs = generate_random_car_traffic(seed=seed)

        fixed_delay = run_fixed_time()
        ai_delay = run_trained_ai(gui=False)
        improvement = ((fixed_delay - ai_delay) / fixed_delay) * 100.0

        fixed_delays.append(fixed_delay)
        ai_delays.append(ai_delay)
        improvements.append(improvement)

        rates = {
            "N": round(avg_probs["N2C"], 2),
            "E": round(avg_probs["E2C"], 2),
            "S": round(avg_probs["S2C"], 2),
            "W": round(avg_probs["W2C"], 2),
        }

        run_records.append({
            "no": i,
            "seed": seed,
            "rates": rates,
            "waktu_berjalan_s": 3600,
            "fixed_time_delay": int(fixed_delay),
            "ai_delay": int(ai_delay),
            "penurunan_delay_persen": round(improvement, 1),
        })

        print(
            f"Result {i:02d}/{num_runs} (Seed #{seed}) -> "
            f"Fixed-Time: {fixed_delay:,} veh-s | "
            f"AI: {ai_delay:,} veh-s | "
            f"Reduction: {improvement:.1f}%\n"
        )

    avg_fixed = statistics.mean(fixed_delays)
    avg_ai = statistics.mean(ai_delays)
    avg_improvement = statistics.mean(improvements)
    std_improvement = statistics.stdev(improvements) if num_runs > 1 else 0.0
    overall_reduction = ((avg_fixed - avg_ai) / avg_fixed) * 100.0

    summary = {
        "num_runs": num_runs,
        "duration_seconds": 3600,
        "avg_fixed_time_delay": round(avg_fixed, 1),
        "avg_ai_delay": round(avg_ai, 1),
        "avg_improvement_percent": round(avg_improvement, 2),
        "overall_delay_reduction_percent": round(overall_reduction, 2),
        "std_improvement_percent": round(std_improvement, 2),
        "runs": run_records,
    }
    JSON_OUT.write_text(json.dumps(summary, indent=2))

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "No",
            "Seed",
            "Waktu Berjalan (s)",
            "Delay Fixed-Time (Veh s)",
            "Delay AI DQN (Veh s)",
            "Penurunan Delay (%)",
        ])
        for r in run_records:
            rt = r["rates"]
            seed_cell = (
                f"Seed #{r['seed']}\n"
                f"Arrival Rates (veh/s)\n"
                f"- N: {rt['N']:.2f},\n"
                f"- E: {rt['E']:.2f},\n"
                f"- S: {rt['S']:.2f},\n"
                f"- W: {rt['W']:.2f}"
            )
            writer.writerow([
                r["no"],
                seed_cell,
                f"{r['waktu_berjalan_s']:,}",
                f"{r['fixed_time_delay']:,}",
                f"{r['ai_delay']:,}",
                f"{r['penurunan_delay_persen']:.1f}",
            ])

    rows_html = []
    for r in run_records:
        rt = r["rates"]
        rows_html.append(f"""
        <tr>
            <td>{r['no']}</td>
            <td>
                Seed #{r['seed']}<br>
                Arrival Rates (veh/s)<br>
                -&nbsp;&nbsp;&nbsp;N: {rt['N']:.2f},<br>
                -&nbsp;&nbsp;&nbsp;E: {rt['E']:.2f},<br>
                -&nbsp;&nbsp;&nbsp;S: {rt['S']:.2f},<br>
                -&nbsp;&nbsp;&nbsp;W: {rt['W']:.2f}
            </td>
            <td>{r['waktu_berjalan_s']:,}</td>
            <td>{r['fixed_time_delay']:,}</td>
            <td>{r['ai_delay']:,}</td>
            <td>{r['penurunan_delay_persen']:.1f}</td>
        </tr>""")

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  table {{
    border-collapse: collapse;
    font-family: "Times New Roman", Times, serif;
    font-size: 12pt;
    width: 100%;
  }}
  th, td {{
    border: 1px solid #000;
    padding: 6px 10px;
    vertical-align: top;
    text-align: left;
  }}
  th {{
    font-weight: normal;
  }}
</style>
</head>
<body>
<table>
  <thead>
    <tr>
      <th>No</th>
      <th><i>Seed</i></th>
      <th>Waktu<br>Berjalan (s)</th>
      <th>Delay<br><i>Fixed-Time</i><br>(Veh s)</th>
      <th>Delay AI<br>DQN (Veh s)</th>
      <th>Penurunan<br>Delay (%)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</body>
</html>"""
    HTML_OUT.write_text(html_doc, encoding="utf-8")

    print("=" * 60)
    print(f"20-SEED (1-HOUR EACH) BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Average Fixed-Time Delay : {avg_fixed:,.1f} vehicle-seconds")
    print(f"Average Trained AI Delay : {avg_ai:,.1f} vehicle-seconds")
    print(f"Mean Delay Reduction     : {avg_improvement:.1f}% (±{std_improvement:.2f}%)")
    print(f"Saved Word/Docs Table    -> {HTML_OUT.name}")
    print(f"Saved CSV & JSON         -> {CSV_OUT.name}, {JSON_OUT.name}")


if __name__ == "__main__":
    runs = 20
    if "--runs" in sys.argv:
        idx = sys.argv.index("--runs") + 1
        if idx < len(sys.argv):
            runs = int(sys.argv[idx])
    run_benchmark(num_runs=runs)
