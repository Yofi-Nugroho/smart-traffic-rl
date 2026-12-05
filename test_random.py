import random
import sys
from pathlib import Path

import torch
import traci

from train import (
    ARMS,
    DEVICE,
    GREEN_TIME,
    TLS_ID,
    WEIGHTS_OUT,
    YELLOW_TIME,
    TrafficDQN,
    get_halting_count,
    get_state,
    map_arm_phases,
)

BASE_DIR = Path(__file__).resolve().parent
SIM_DIR = BASE_DIR / "sim_env"
RANDOM_ROUTES = SIM_DIR / "routes_random.rou.xml"
RANDOM_CFG = SIM_DIR / "sim_random.sumocfg"

OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
ALL_DIRS = ["N", "E", "S", "W"]

def generate_random_car_traffic(seed=None):
    """Generates a 1-hour stochastic car-only traffic scenario with shifting 15-min waves."""
    if seed is not None:
        random.seed(seed)

    lines = [
        "<routes>",
        '    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="4.5" maxSpeed="13.89"/>',
    ]

    print("Generated Random Car-Only Traffic Pattern (Arrival Probabilities/sec):")
    print("Window (s)  |  North  |  East   |  South  |  West")
    print("-" * 53)

    avg_probs = {arm: 0.0 for arm in ARMS}

    for period_idx in range(4):
        begin = period_idx * 900
        end = (period_idx + 1) * 900
        arm_probs = {}

        for arm in ARMS:
            origin = arm[0]
            
            total_prob = random.uniform(0.02, 0.22)
            arm_probs[arm] = total_prob
            avg_probs[arm] += total_prob / 4.0

            straight_dir = OPPOSITE[origin]
            turn_dirs = [d for d in ALL_DIRS if d not in (origin, straight_dir)]

            
            straight_prob = round(total_prob * 0.75, 4)
            turn_split = random.uniform(0.3, 0.7)
            turn1_prob = round(total_prob * 0.25 * turn_split, 4)
            turn2_prob = round(total_prob * 0.25 * (1.0 - turn_split), 4)

            flows = [
                (f"C2{straight_dir}", straight_prob, "straight"),
                (f"C2{turn_dirs[0]}", turn1_prob, "turn1"),
                (f"C2{turn_dirs[1]}", turn2_prob, "turn2"),
            ]

            for idx, (dest, prob, label) in enumerate(flows):
                if prob >= 0.001:
                    flow_id = f"rand_p{period_idx}_{arm}_{label}_{idx}"
                    lines.append(
                        f'    <flow id="{flow_id}" type="car" begin="{begin}" end="{end}" '
                        f'probability="{prob}" from="{arm}" to="{dest}"/>'
                    )

        print(
            f"{begin:04d} - {end:04d} | "
            f" {arm_probs['N2C']:.3f}  | "
            f" {arm_probs['E2C']:.3f}  | "
            f" {arm_probs['S2C']:.3f}  | "
            f" {arm_probs['W2C']:.3f}"
        )

    lines.append("</routes>")
    RANDOM_ROUTES.write_text("\n".join(lines) + "\n")

    RANDOM_CFG.write_text(
        "<configuration>\n"
        "    <input>\n"
        '        <net-file value="intersection.net.xml"/>\n'
        '        <route-files value="routes_random.rou.xml"/>\n'
        "    </input>\n"
        "    <time>\n"
        '        <begin value="0"/>\n'
        '        <end value="3600"/>\n'
        "    </time>\n"
        "</configuration>\n"
    )
    print("-" * 53)
    return avg_probs

def run_fixed_time():
    traci.start(["sumo", "-c", str(RANDOM_CFG), "--no-step-log", "true", "--waiting-time-memory", "1000"])
    total_delay = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        total_delay += get_halting_count()
    traci.close()
    return total_delay

def run_trained_ai(gui=False):
    if not WEIGHTS_OUT.exists():
        raise FileNotFoundError("traffic_dqn_weights.pth not found. Run `python train.py` first.")

    model = TrafficDQN().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS_OUT, map_location=DEVICE))
    model.eval()

    binary = "sumo-gui" if gui else "sumo"
    cmd = [binary, "-c", str(RANDOM_CFG), "--no-step-log", "true", "--waiting-time-memory", "1000"]
    if gui:
        cmd.extend(["--start", "--delay", "30"])
    traci.start(cmd)

    arm_to_green, arm_to_yellow = map_arm_phases(TLS_ID)
    current_arm_idx = 0
    traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
    total_delay = 0

    while traci.simulation.getMinExpectedNumber() > 0:
        state = get_state(current_arm_idx)
        with torch.no_grad():
            q_vals = model(torch.tensor(state, device=DEVICE).unsqueeze(0))
            action = int(torch.argmax(q_vals, dim=1).item())

        if action != current_arm_idx:
            traci.trafficlight.setPhase(TLS_ID, arm_to_yellow[ARMS[current_arm_idx]])
            for _ in range(YELLOW_TIME):
                if traci.simulation.getMinExpectedNumber() <= 0:
                    break
                traci.simulationStep()
                total_delay += get_halting_count()

        current_arm_idx = action
        traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
        for _ in range(GREEN_TIME):
            if traci.simulation.getMinExpectedNumber() <= 0:
                break
            traci.simulationStep()
            total_delay += get_halting_count()

    traci.close()
    return total_delay

if __name__ == "__main__":
    use_gui = "--gui" in sys.argv
    seed_val = None
    if "--seed" in sys.argv:
        seed_idx = sys.argv.index("--seed") + 1
        if seed_idx < len(sys.argv):
            seed_val = int(sys.argv[seed_idx])

    generate_random_car_traffic(seed=seed_val)

    print("Running Fixed-Time Baseline on random pattern...")
    fixed_delay = run_fixed_time()

    print("Running Trained DQN Agent on the exact same random pattern...")
    ai_delay = run_trained_ai(gui=use_gui)

    improvement = ((fixed_delay - ai_delay) / fixed_delay) * 100.0
    print("\n=== RANDOM PATTERN EVALUATION RESULTS ===")
    print(f"Fixed-Time Delay : {fixed_delay:,} vehicle-seconds")
    print(f"Trained AI Delay : {ai_delay:,} vehicle-seconds")
    print(f"Delay Reduction  : {improvement:+.2f}%")