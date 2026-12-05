import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import traci

from test_random import RANDOM_CFG, generate_random_car_traffic
from train import (
    ARMS,
    BATCH_SIZE,
    DEVICE,
    GAMMA,
    GREEN_TIME,
    LR,
    MEMORY_SIZE,
    SUMO_CFG,
    TLS_ID,
    WEIGHTS_OUT,
    YELLOW_TIME,
    TrafficDQN,
    get_halting_count,
    get_state,
    get_total_wait,
    map_arm_phases,
)

EPISODES = 80
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.955  
VAL_EVERY = 10     

def run_episode_fixed_time(cfg_path):
    traci.start(["sumo", "-c", str(cfg_path), "--no-step-log", "true", "--waiting-time-memory", "1000"])
    total_delay = 0
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()
        total_delay += get_halting_count()
    traci.close()
    return total_delay

def evaluate_policy(policy_net, cfg_path):
    policy_net.eval()
    traci.start(["sumo", "-c", str(cfg_path), "--no-step-log", "true", "--waiting-time-memory", "1000"])
    arm_to_green, arm_to_yellow = map_arm_phases(TLS_ID)
    current_arm_idx = 0
    traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
    total_delay = 0

    while traci.simulation.getMinExpectedNumber() > 0:
        state = get_state(current_arm_idx)
        with torch.no_grad():
            q_vals = policy_net(torch.tensor(state, device=DEVICE).unsqueeze(0))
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
    policy_net.train()
    return total_delay

def compute_validation_baseline():
    """Measures fixed-time baseline across 3 fixed scenarios: Heavy N-S + Random Seeds 99 & 100."""
    delays = [run_episode_fixed_time(SUMO_CFG)]
    for val_seed in (99, 100):
        generate_random_car_traffic(seed=val_seed)
        delays.append(run_episode_fixed_time(RANDOM_CFG))
    return sum(delays)

def evaluate_validation_suite(policy_net):
    delays = [evaluate_policy(policy_net, SUMO_CFG)]
    for val_seed in (99, 100):
        generate_random_car_traffic(seed=val_seed)
        delays.append(evaluate_policy(policy_net, RANDOM_CFG))
    return sum(delays)

def train_generalized():
    print(f"Training Generalized DQN on {DEVICE} for {EPISODES} randomized episodes...")
    val_baseline = compute_validation_baseline()
    print(f"Fixed Validation Suite Baseline Delay: {val_baseline:,} vehicle-seconds\n")

    policy_net = TrafficDQN().to(DEVICE)
    target_net = TrafficDQN().to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()
    memory = deque(maxlen=MEMORY_SIZE)

    epsilon = EPS_START
    best_val_delay = float("inf")

    for ep in range(1, EPISODES + 1):
        
        if ep % 4 == 0:
            active_cfg = SUMO_CFG
            scenario_tag = "Rush-Hour"
        else:
            generate_random_car_traffic(seed=1000 + ep)
            active_cfg = RANDOM_CFG
            scenario_tag = "Random   "

        traci.start(["sumo", "-c", str(active_cfg), "--no-step-log", "true", "--waiting-time-memory", "1000"])
        arm_to_green, arm_to_yellow = map_arm_phases(TLS_ID)

        current_arm_idx = 0
        traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
        state = get_state(current_arm_idx)
        prev_wait = get_total_wait()
        ep_delay = 0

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
                    ep_delay += get_halting_count()

            current_arm_idx = action
            traci.trafficlight.setPhase(TLS_ID, arm_to_green[ARMS[current_arm_idx]])
            for _ in range(GREEN_TIME):
                if traci.simulation.getMinExpectedNumber() <= 0:
                    break
                traci.simulationStep()
                ep_delay += get_halting_count()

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
        print(f"Ep {ep:02d}/{EPISODES} [{scenario_tag}] | Delay: {ep_delay:,} veh-s | Eps: {epsilon:.2f}")

        if ep % VAL_EVERY == 0 or ep == EPISODES:
            val_delay = evaluate_validation_suite(policy_net)
            val_imp = ((val_baseline - val_delay) / val_baseline) * 100.0
            saved_flag = ""
            if val_delay < best_val_delay:
                best_val_delay = val_delay
                torch.save(policy_net.state_dict(), WEIGHTS_OUT)
                saved_flag = " <-- Saved New Best Weights!"
            print(f"   >>> Validation Delay: {val_delay:,} veh-s ({val_imp:+.2f}% vs Fixed-Time){saved_flag}")

    best_imp = ((val_baseline - best_val_delay) / val_baseline) * 100.0
    print(f"\nGeneralized training complete! Best Validation Delay Reduction: {best_imp:+.2f}%")

if __name__ == "__main__":
    train_generalized()