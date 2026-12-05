import json
import random
import sys
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import traci


BASE_DIR = Path(__file__).resolve().parent
SUMO_CFG = BASE_DIR / "sim_env" / "sim.sumocfg"
WEIGHTS_OUT = BASE_DIR / "traffic_dqn_weights.pth"
METRICS_OUT = BASE_DIR / "training_results.json"
PLOT_OUT = BASE_DIR / "training_curve.png"

ARMS = ["N2C", "E2C", "S2C", "W2C"]
TLS_ID = "C"

EPISODES = 40
GREEN_TIME = 10      
YELLOW_TIME = 3      
BATCH_SIZE = 64
GAMMA = 0.95
LR = 1e-3
MEMORY_SIZE = 30000
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.92     

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TrafficDQN(nn.Module):
    def __init__(self, state_dim=12, action_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def map_arm_phases(tls_id=TLS_ID):
    """Maps N2C, E2C, S2C, W2C to their exact SUMO green & yellow phase indices."""
    links = traci.trafficlight.getControlledLinks(tls_id)
    logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
    num_phases = len(logic.phases)
    arm_to_green = {}

    for p_idx, phase in enumerate(logic.phases):
        state = phase.state
        if "y" in state or "Y" in state:
            continue
        for link_idx, signal in enumerate(state):
            if signal in ("G", "g") and link_idx < len(links) and links[link_idx]:
                edge_id = links[link_idx][0][0].split("_")[0]
                if edge_id in ARMS and edge_id not in arm_to_green:
                    arm_to_green[edge_id] = p_idx

    arm_to_yellow = {arm: (g_idx + 1) % num_phases for arm, g_idx in arm_to_green.items()}
    return arm_to_green, arm_to_yellow

def get_state(current_arm_idx):
    """Returns 12D state vector: [4 normalized queues, 4 normalized wait times, 4 one-hot active arm]."""
    queues = [min(traci.edge.getLastStepHaltingNumber(arm) / 30.0, 2.0) for arm in ARMS]
    waits = [min(traci.edge.getWaitingTime(arm) / 600.0, 2.0) for arm in ARMS]
    one_hot = [1.0 if i == current_arm_idx else 0.0 for i in range(4)]
    return np.array(queues + waits + one_hot, dtype=np.float32)

def get_total_wait():
    return sum(traci.edge.getWaitingTime(arm) for arm in ARMS)

def get_halting_count():
    return sum(traci.edge.getLastStepHaltingNumber(arm) for arm in ARMS)

def start_sumo(gui=False):
    binary = "sumo-gui" if gui else "sumo"
    cmd = [binary, "-c", str(SUMO_CFG), "--no-step-log", "true", "--waiting-time-memory", "1000"]
    if gui:
        cmd.extend(["--start", "--delay", "30"])
    traci.start(cmd)

def run_fixed_time_baseline():
    """Evaluates SUMO default fixed-time controller for 1 episode."""
    start_sumo(gui=False)
    total_delay_veh_sec = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        total_delay_veh_sec += get_halting_count()
    traci.close()
    return total_delay_veh_sec

def train():
    print(f"Running on device: {DEVICE}")
    print("Evaluating Fixed-Time Baseline...")
    baseline_delay = run_fixed_time_baseline()
    print(f"Fixed-Time Baseline Total Delay: {baseline_delay:,} vehicle-seconds\n")

    policy_net = TrafficDQN().to(DEVICE)
    target_net = TrafficDQN().to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()
    memory = deque(maxlen=MEMORY_SIZE)

    epsilon = EPS_START
    episode_delays = []
    best_delay = float("inf")

    for ep in range(1, EPISODES + 1):
        start_sumo(gui=False)
        arm_to_green, arm_to_yellow = map_arm_phases(TLS_ID)

        current_arm_idx = 0
        traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
        state = get_state(current_arm_idx)
        prev_wait = get_total_wait()
        total_delay_veh_sec = 0

        while traci.simulation.getMinExpectedNumber() > 0:
            if random.random() < epsilon:
                action = random.randrange(4)
            else:
                with torch.no_grad():
                    q_vals = policy_net(torch.tensor(state, device=DEVICE).unsqueeze(0))
                    action = int(torch.argmax(q_vals, dim=1).item())

            if action != current_arm_idx:
                traci.trafficlight.setPhase(TLS_ID, arm_to_yellow[ARMS[current_arm_idx]])
                for _ in range(YELLOW_TIME):
                    if traci.simulation.getMinExpectedNumber() <= 0:
                        break
                    traci.simulationStep()
                    total_delay_veh_sec += get_halting_count()

            current_arm_idx = action
            traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
            for _ in range(GREEN_TIME):
                if traci.simulation.getMinExpectedNumber() <= 0:
                    break
                traci.simulationStep()
                total_delay_veh_sec += get_halting_count()

            next_state = get_state(current_arm_idx)
            curr_wait = get_total_wait()
            done = traci.simulation.getMinExpectedNumber() <= 0

            reward = ((prev_wait - curr_wait) / 100.0) - (0.02 * get_halting_count())
            prev_wait = curr_wait

            memory.append((state, action, reward, next_state, float(done)))
            state = next_state

            if len(memory) >= BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                s_b, a_b, r_b, ns_b, d_b = zip(*batch)

                s_t = torch.tensor(np.array(s_b), device=DEVICE)
                a_t = torch.tensor(a_b, dtype=torch.int64, device=DEVICE).unsqueeze(1)
                r_t = torch.tensor(r_b, dtype=torch.float32, device=DEVICE).unsqueeze(1)
                ns_t = torch.tensor(np.array(ns_b), device=DEVICE)
                d_t = torch.tensor(d_b, dtype=torch.float32, device=DEVICE).unsqueeze(1)

                q_pred = policy_net(s_t).gather(1, a_t)
                with torch.no_grad():
                    q_next = target_net(ns_t).max(dim=1, keepdim=True)[0]
                    q_target = r_t + GAMMA * q_next * (1.0 - d_t)

                loss = loss_fn(q_pred, q_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        traci.close()

        if ep % 5 == 0:
            target_net.load_state_dict(policy_net.state_dict())

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        episode_delays.append(total_delay_veh_sec)
        improvement = ((baseline_delay - total_delay_veh_sec) / baseline_delay) * 100.0

        if total_delay_veh_sec < best_delay:
            best_delay = total_delay_veh_sec
            torch.save(policy_net.state_dict(), WEIGHTS_OUT)

        print(
            f"Episode {ep:02d}/{EPISODES} | "
            f"Delay: {total_delay_veh_sec:,} veh-s | "
            f"vs Fixed-Time: {improvement:+.1f}% | "
            f"Epsilon: {epsilon:.2f}"
        )

    best_improvement = ((baseline_delay - best_delay) / baseline_delay) * 100.0
    results = {
        "baseline_fixed_time_delay": int(baseline_delay),
        "best_ai_delay": int(best_delay),
        "improvement_percent": round(best_improvement, 2),
        "episode_delays": [int(d) for d in episode_delays],
    }
    METRICS_OUT.write_text(json.dumps(results, indent=2))

    plt.figure(figsize=(9, 4.5))
    plt.plot(range(1, EPISODES + 1), episode_delays, marker="o", label="DQN AI Agent")
    plt.axhline(baseline_delay, color="red", linestyle="--", label="Fixed-Time Baseline")
    plt.title("Traffic Delay Optimization: DQN AI vs. Fixed-Time Control")
    plt.xlabel("Training Episode")
    plt.ylabel("Total Delay (vehicle-seconds)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=150)

    print(f"\nTraining complete! Best AI Delay: {best_delay:,} veh-s ({best_improvement:+.1f}% vs Fixed-Time)")
    print(f"Saved weights -> {WEIGHTS_OUT.name}")
    print(f"Saved metrics -> {METRICS_OUT.name}")
    print(f"Saved chart   -> {PLOT_OUT.name}")

def watch_trained_agent():
    """Opens sumo-gui so you can watch the trained AI agent control traffic live."""
    if not WEIGHTS_OUT.exists():
        print("No trained weights found. Run `python train.py` first.")
        return

    model = TrafficDQN().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS_OUT, map_location=DEVICE))
    model.eval()

    start_sumo(gui=True)
    arm_to_green, arm_to_yellow = map_arm_phases(TLS_ID)
    current_arm_idx = 0
    traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])

    while traci.simulation.getMinExpectedNumber() > 0:
        state = get_state(current_arm_idx)
        with torch.no_grad():
            action = int(torch.argmax(model(torch.tensor(state, device=DEVICE).unsqueeze(0)), dim=1).item())

        if action != current_arm_idx:
            traci.trafficlight.setPhase(TLS_ID, arm_to_yellow[ARMS[current_arm_idx]])
            for _ in range(YELLOW_TIME):
                if traci.simulation.getMinExpectedNumber() <= 0:
                    break
                traci.simulationStep()

        current_arm_idx = action
        traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
        for _ in range(GREEN_TIME):
            if traci.simulation.getMinExpectedNumber() <= 0:
                break
            traci.simulationStep()

    traci.close()

if __name__ == "__main__":
    if "--gui" in sys.argv:
        watch_trained_agent()
    else:
        train()