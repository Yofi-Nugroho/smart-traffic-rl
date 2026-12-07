import csv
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
CSV_OUT = BASE_DIR / "benchmark_20seeds_1hr.csv"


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

        run_records.append([
            i,
            f"Seed #{seed}",
            f"{avg_probs['N2C']:.2f}",
            f"{avg_probs['E2C']:.2f}",
            f"{avg_probs['S2C']:.2f}",
            f"{avg_probs['W2C']:.2f}",
            3600,
            int(fixed_delay),
            int(ai_delay),
            round(improvement, 1),
        ])

        print(
            f"Result {i:02d}/{num_runs} (Seed #{seed}) -> "
            f"Fixed-Time: {fixed_delay:,} veh-s | "
            f"AI: {ai_delay:,} veh-s | "
            f"Reduction: {improvement:.1f}%\n"
        )

    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "No",
            "Seed",
            "Arrival Rate N (veh/s)",
            "Arrival Rate E (veh/s)",
            "Arrival Rate S (veh/s)",
            "Arrival Rate W (veh/s)",
            "Waktu Berjalan (s)",
            "Delay Fixed-Time (Veh s)",
            "Delay AI DQN (Veh s)",
            "Penurunan Delay (%)",
        ])
        writer.writerows(run_records)

    avg_fixed = statistics.mean(fixed_delays)
    avg_ai = statistics.mean(ai_delays)
    avg_improvement = statistics.mean(improvements)
    std_improvement = statistics.stdev(improvements) if num_runs > 1 else 0.0

    print("=" * 60)
    print("20-SEED (1-HOUR EACH) BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Average Fixed-Time Delay : {avg_fixed:,.1f} vehicle-seconds")
    print(f"Average Trained AI Delay : {avg_ai:,.1f} vehicle-seconds")
    print(f"Mean Delay Reduction     : {avg_improvement:.1f}% (±{std_improvement:.2f}%)")
    print(f"Saved CSV                -> {CSV_OUT.name}")


if __name__ == "__main__":
    runs = 20
    if "--runs" in sys.argv:
        idx = sys.argv.index("--runs") + 1
        if idx < len(sys.argv):
            runs = int(sys.argv[idx])
    run_benchmark(num_runs=runs)