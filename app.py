import os
import time
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Dynamic AI Traffic Light", page_icon="🚦", layout="wide")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class TrafficDQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def load_model():
    model = TrafficDQN()
    weights = torch.load(os.path.join(BASE_DIR, "traffic_dqn_weights.pth"), map_location="cpu")
    model.load_state_dict(weights)
    model.eval()
    return model

def new_controller_state():
    return {
        "queues": np.zeros(4, dtype=float),
        "waits": np.zeros(4, dtype=float),
        "active": 0,
        "timer": 0,
        "yellow": 0,
        "next_arm": 0,
        "delay": 0.0,
        "cleared": 0.0,
    }

def reset_simulation(seed=None):
    if seed is None:
        seed = int(np.random.randint(1, 10000))
    rng = np.random.default_rng(seed)
    st.session_state["seed"] = seed
    st.session_state["rates"] = rng.uniform(0.06, 0.34, size=4)
    st.session_state["clock"] = 0
    st.session_state["fixed"] = new_controller_state()
    st.session_state["ai"] = new_controller_state()
    st.session_state["history_fixed"] = []
    st.session_state["history_ai"] = []

def step_controller(ctrl, arrivals, model=None):
    ctrl["queues"] = np.minimum(30.0, ctrl["queues"] + arrivals)
    active = ctrl["active"]

    if ctrl["yellow"] > 0:
        ctrl["yellow"] -= 1
        if ctrl["yellow"] == 0:
            ctrl["active"] = ctrl["next_arm"]
            ctrl["timer"] = 0
    else:
        discharged = min(ctrl["queues"][active], 1.8)
        ctrl["queues"][active] = max(0.0, ctrl["queues"][active] - discharged)
        ctrl["cleared"] += discharged
        if ctrl["queues"][active] < 0.5:
            ctrl["waits"][active] = 0.0
        else:
            ctrl["waits"][active] = max(0.0, ctrl["waits"][active] - discharged * 12.0)
        ctrl["timer"] += 1

        if model is not None:
            if ctrl["timer"] >= 10:
                state = np.concatenate(
                    [
                        np.minimum(ctrl["queues"] / 30.0, 1.0),
                        np.minimum(ctrl["waits"] / 300.0, 1.0),
                        np.eye(4)[active],
                    ]
                ).astype(np.float32)
                with torch.no_grad():
                    chosen = int(torch.argmax(model(torch.tensor(state))).item())
                if chosen != active:
                    ctrl["yellow"] = 3
                    ctrl["next_arm"] = chosen
                else:
                    ctrl["timer"] = 0
        else:
            if ctrl["timer"] >= 30:
                ctrl["yellow"] = 3
                ctrl["next_arm"] = (active + 1) % 4

    for i in range(4):
        if i != ctrl["active"] or ctrl["yellow"] > 0:
            if ctrl["queues"][i] > 0.1:
                ctrl["waits"][i] = min(300.0, ctrl["waits"][i] + ctrl["queues"][i])
                ctrl["delay"] += ctrl["queues"][i]


def step_both(model):
    rng = np.random.default_rng()
    arrivals = rng.poisson(st.session_state["rates"])
    st.session_state["clock"] += 1
    step_controller(st.session_state["fixed"], arrivals, model=None)
    step_controller(st.session_state["ai"], arrivals, model=model)

    st.session_state["history_fixed"].append(round(float(np.sum(st.session_state["fixed"]["queues"])), 1))
    st.session_state["history_ai"].append(round(float(np.sum(st.session_state["ai"]["queues"])), 1))

def draw_intersection(ctrl):
    queues = ctrl["queues"]
    active = ctrl["active"]
    yellow = ctrl["yellow"]

    colors = []
    for i in range(4):
        if i == active:
            colors.append("#eab308" if yellow > 0 else "#22c55e")
        else:
            colors.append("#ef4444")

    q_len = [min(int((q / 30.0) * 85), 85) for q in queues]

    html = f"""
    <div style="display:flex; justify-content:center; font-family:sans-serif;">
      <svg width="310" height="295" viewBox="0 0 310 295" style="background:#0f172a; border-radius:12px; border:1px solid #334155;">
        <!-- Roads -->
        <rect x="122" y="10" width="66" height="275" fill="#334155"/>
        <rect x="18" y="114" width="274" height="66" fill="#334155"/>
        <line x1="155" y1="10" x2="155" y2="114" stroke="#94a3b8" stroke-dasharray="5,5"/>
        <line x1="155" y1="180" x2="155" y2="285" stroke="#94a3b8" stroke-dasharray="5,5"/>
        <line x1="18" y1="147" x2="122" y2="147" stroke="#94a3b8" stroke-dasharray="5,5"/>
        <line x1="188" y1="147" x2="292" y2="147" stroke="#94a3b8" stroke-dasharray="5,5"/>

        <!-- Queued Vehicle Bars -->
        <rect x="161" y="{105 - q_len[0]}" width="20" height="{q_len[0]}" rx="3" fill="#38bdf8"/>
        <rect x="197" y="153" width="{q_len[1]}" height="20" rx="3" fill="#38bdf8"/>
        <rect x="129" y="189" width="20" height="{q_len[2]}" rx="3" fill="#38bdf8"/>
        <rect x="{113 - q_len[3]}" y="121" width="{q_len[3]}" height="20" rx="3" fill="#38bdf8"/>

        <!-- Traffic Lights -->
        <circle cx="171" cy="108" r="8" fill="{colors[0]}" stroke="#fff" stroke-width="2"/>
        <circle cx="194" cy="163" r="8" fill="{colors[1]}" stroke="#fff" stroke-width="2"/>
        <circle cx="139" cy="186" r="8" fill="{colors[2]}" stroke="#fff" stroke-width="2"/>
        <circle cx="116" cy="131" r="8" fill="{colors[3]}" stroke="#fff" stroke-width="2"/>

        <!-- Arm Queue Labels -->
        <text x="155" y="24" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="middle">N: {int(round(queues[0]))} veh</text>
        <text x="286" y="104" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="end">E: {int(round(queues[1]))} veh</text>
        <text x="155" y="280" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="middle">S: {int(round(queues[2]))} veh</text>
        <text x="24" y="104" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="start">W: {int(round(queues[3]))} veh</text>
      </svg>
    </div>
    """
    components.html(html, height=305)

st.title("Dynamic AI Traffic Light (DQN vs. Fixed Timing)")
st.caption("AI Final Project: LH01 - Group 2")
st.header("Live Random Case: Fixed Timing vs. AI DQN")

model = load_model()

if "seed" not in st.session_state:
    reset_simulation(seed=42)
if "running" not in st.session_state:
    st.session_state["running"] = False

b1, b2, b3 = st.columns([1.2, 1.2, 2.6])
if b1.button(
    "⏸️ Pause" if st.session_state["running"] else "▶️ Start Simulation",
    type="primary",
    use_container_width=True,
):
    st.session_state["running"] = not st.session_state["running"]
    st.rerun()

if b2.button("🎲 New Random Case", use_container_width=True):
    reset_simulation()
    st.rerun()

rates = st.session_state["rates"]
b3.info(
    f"**Seed #{st.session_state['seed']}** | Clock: **{st.session_state['clock']}s** | "
    f"Arrival Rates (veh/s) — N: `{rates[0]:.2f}`, E: `{rates[1]:.2f}`, S: `{rates[2]:.2f}`, W: `{rates[3]:.2f}`"
)

if st.session_state["running"]:
    step_both(model)

fixed_ctrl = st.session_state["fixed"]
ai_ctrl = st.session_state["ai"]

col_fixed, col_ai = st.columns(2)

with col_fixed:
    st.subheader("⏱️ Conventional Fixed-Time (30s Cycle)")
    m1, m2 = st.columns(2)
    m1.metric("Queued Cars", f"{int(round(np.sum(fixed_ctrl['queues'])))} veh")
    m2.metric("Total Delay", f"{fixed_ctrl['delay']:,.0f} veh·s", delta="30s round-robin", delta_color="off")
    draw_intersection(fixed_ctrl)

with col_ai:
    st.subheader("🧠 AI DQN Controller (Adaptive)")
    saving = (
        ((fixed_ctrl["delay"] - ai_ctrl["delay"]) / fixed_ctrl["delay"]) * 100
        if fixed_ctrl["delay"] > 0
        else 0.0
    )
    m1, m2 = st.columns(2)
    m1.metric("Queued Cars", f"{int(round(np.sum(ai_ctrl['queues'])))} veh")
    m2.metric("Total Delay", f"{ai_ctrl['delay']:,.0f} veh·s", delta=f"{-saving:.1f}% vs Fixed", delta_color="inverse")
    draw_intersection(ai_ctrl)

if st.session_state["history_fixed"]:
    st.subheader("Live Total Queue Comparison (Same Random Traffic)")
    st.line_chart(
        {
            "Fixed-Time Queue (vehicles)": st.session_state["history_fixed"],
            "AI DQN Queue (vehicles)": st.session_state["history_ai"],
        },
        height=240,
    )

if st.session_state["running"]:
    time.sleep(0.35)
    st.rerun()