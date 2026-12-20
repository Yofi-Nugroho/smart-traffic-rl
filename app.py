import os
import time
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Dynamic AI Traffic Light", layout="wide")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARM_NAMES = ["North (N)", "East (E)", "South (S)", "West (W)"]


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
    weights = torch.load(
        os.path.join(BASE_DIR, "traffic_dqn_weights.pth"), map_location="cpu"
    )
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
    st.session_state["history_fixed"] = [0.0]
    st.session_state["history_ai"] = [0.0]


def step_controller(ctrl, arrivals, model=None):
    ctrl["queues"] = np.minimum(30.0, ctrl["queues"] + arrivals)
    active = ctrl["active"]

    if ctrl["yellow"] > 0:
        ctrl["yellow"] -= 1
        if ctrl["yellow"] == 0:
            ctrl["active"] = ctrl["next_arm"]
            ctrl["timer"] = 0
    else:
        # 2-lane green discharge capacity (~1.8 veh/s)
        discharged = min(ctrl["queues"][active], 1.8)
        ctrl["queues"][active] = max(0.0, ctrl["queues"][active] - discharged)
        ctrl["cleared"] += discharged
        if ctrl["queues"][active] < 0.5:
            ctrl["waits"][active] = 0.0
        else:
            ctrl["waits"][active] = max(0.0, ctrl["waits"][active] - discharged * 12.0)
        ctrl["timer"] += 1

        if model is not None:
            # AI DQN evaluates every 10 seconds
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
            # Conventional Fixed-Time switches every 30 seconds in round-robin order
            if ctrl["timer"] >= 30:
                ctrl["yellow"] = 3
                ctrl["next_arm"] = (active + 1) % 4

    # Accumulate waiting time & delay on red arms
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

    st.session_state["history_fixed"].append(
        round(float(np.sum(st.session_state["fixed"]["queues"])), 1)
    )
    st.session_state["history_ai"].append(
        round(float(np.sum(st.session_state["ai"]["queues"])), 1)
    )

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

    if yellow > 0:
        dot_color = "#eab308"
        status_bg = "#422006"
        status_border = "#a16207"
        status_text = f"Yellow — switching to {ARM_NAMES[ctrl['next_arm']]}"
    else:
        dot_color = "#22c55e"
        status_bg = "#052e16"
        status_border = "#15803d"
        status_text = f"Green: {ARM_NAMES[active]} — cars passing"

    q_len = [min(int((q / 30.0) * 85), 85) for q in queues]

    html = f"""
    <div style="display:flex; flex-direction:column; align-items:center; font-family:sans-serif; margin:0; padding:0;">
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
        <text x="155" y="24" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="middle">N: {int(round(queues[0]))} cars</text>
        <text x="286" y="104" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="end">E: {int(round(queues[1]))} cars</text>
        <text x="155" y="280" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="middle">S: {int(round(queues[2]))} cars</text>
        <text x="24" y="104" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="start">W: {int(round(queues[3]))} cars</text>
      </svg>
      <div style="margin-top:8px; padding:5px 12px; border-radius:999px; background:{status_bg}; border:1px solid {status_border}; color:#f8fafc; font-size:12px; display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:9px; height:9px; border-radius:50%; background:{dot_color};"></span>
        <span>{status_text}</span>
      </div>
    </div>
    """
    components.html(html, height=345)


st.title("Dynamic AI Traffic Light (DQN vs. Fixed Timing)")
st.caption("AI Final Project: LH01 - Group 2")
st.write(
    "This live simulation puts two 4-way intersections side by side and feeds them the "
    "**exact same incoming cars**—one controlled by a traditional timer, and one controlled "
    "by an AI model—so you can see which one keeps traffic moving faster."
)

model = load_model()

if "seed" not in st.session_state:
    reset_simulation()
if "running" not in st.session_state:
    st.session_state["running"] = False

b1, b2, b3 = st.columns([1.2, 1.2, 2.8])
if b1.button(
    "Pause Simulation" if st.session_state["running"] else "Start Simulation",
    type="primary",
    use_container_width=True,
    help="Starts or pauses the live traffic simulation. Each update advances 1 simulated second.",
):
    st.session_state["running"] = not st.session_state["running"]
    st.rerun()

if b2.button(
    "New Random Case",
    use_container_width=True,
    help="Generates a new random traffic scenario (new Seed and new car arrival speeds per road).",
):
    reset_simulation()
    st.rerun()

rates = st.session_state["rates"]
b3.info(
    f"**Scenario Seed #{st.session_state['seed']}** | "
    f"Elapsed Time: **{st.session_state['clock']}s** | "
    f"Average Cars Arriving/sec — "
    f"North: `{rates[0]:.2f}`, East: `{rates[1]:.2f}`, South: `{rates[2]:.2f}`, West: `{rates[3]:.2f}`"
)

st.caption(
    "**Quick Visual Guide:** "
    "**Blue bars** = cars waiting in line (longer bar = longer jam)  •  "
    "**Circles** = traffic lights (Green = go, Yellow = 3s safety switch, Red = stop)  •  "
    "**veh·s (vehicle-seconds)** = total waiting time added up across all stopped cars (lower is better)."
)

if st.session_state["running"]:
    step_both(model)

fixed_ctrl = st.session_state["fixed"]
ai_ctrl = st.session_state["ai"]

col_fixed, col_ai = st.columns(2)

with col_fixed:
    st.subheader("Conventional Fixed-Time (30s Cycle)")
    st.caption(
        "Follows a rigid timer: gives each road 30 seconds of green in a fixed loop "
        "(N → E → S → W), even if that road is empty."
    )
    m1, m2 = st.columns(2)
    m1.metric(
        "Cars Currently Waiting",
        f"{int(round(np.sum(fixed_ctrl['queues'])))} cars",
        help="How many cars are currently stopped across all 4 roads combined right now.",
    )
    m2.metric(
        "Total Delay (veh·s)",
        f"{fixed_ctrl['delay']:,.0f} veh·s",
        delta="Fixed 30s loop",
        delta_color="off",
        help="Cumulative waiting time across every car since time 0s. Every second 1 car sits at a red light adds 1 veh·s.",
    )
    draw_intersection(fixed_ctrl)

with col_ai:
    st.subheader("AI DQN Controller (Adaptive)")
    st.caption(
        "Checks queue length and wait time every 10 seconds, then gives the green light "
        "to whichever road needs clearing most."
    )
    if fixed_ctrl["delay"] > 0:
        saving = ((fixed_ctrl["delay"] - ai_ctrl["delay"]) / fixed_ctrl["delay"]) * 100.0
        delta_str = f"{-saving:+.1f}% vs Fixed-Time"
        delta_clr = "inverse"
    else:
        delta_str = "Press Start to compare"
        delta_clr = "off"

    m1, m2 = st.columns(2)
    m1.metric(
        "Cars Currently Waiting",
        f"{int(round(np.sum(ai_ctrl['queues'])))} cars",
        help="How many cars are currently stopped across all 4 roads combined right now.",
    )
    m2.metric(
        "Total Delay (veh·s)",
        f"{ai_ctrl['delay']:,.0f} veh·s",
        delta=delta_str,
        delta_color=delta_clr,
        help="Cumulative waiting time since time 0s. Green negative % means the AI kept drivers waiting LESS than Fixed-Time.",
    )
    draw_intersection(ai_ctrl)

st.subheader("Live Traffic Jam Tracker (Total Cars Waiting Over Time)")
st.caption(
    "Each point along the bottom (horizontal axis) is 1 second of simulated time. "
    "The height (vertical axis) is the total number of cars stuck waiting across all 4 roads. "
    "**Lower line = shorter traffic jam = better performance.**"
)
st.line_chart(
    {
        "Fixed-Time (Traditional 30s Timer)": st.session_state["history_fixed"],
        "AI DQN (Adaptive Model)": st.session_state["history_ai"],
    },
    x_label="Simulation Time (seconds)",
    y_label="Total Waiting Cars (vehicles)",
    height=260,
)

with st.expander("New here? Detailed Guide to Every Term"):
    st.markdown(
        """
- **What is `veh·s` (vehicle-seconds)?**
  Think of it like *man-hours*: it multiplies **how many cars** are stopped by **how many seconds** they wait. For example, **100 `veh·s`** is the exact same total congestion as 1 car waiting 100 seconds, or 10 cars each waiting 10 seconds. Lower numbers mean less fuel wasted and faster trips.
- **What does the percentage under the AI's Total Delay mean?**
  It compares the AI's total waiting time against Fixed-Time. A **green negative number** (like `-35.0% vs Fixed-Time`) means drivers spent **35% less time waiting** with the AI.
- **What is a `Seed`?**
  It is the ID number for a random traffic scenario. Clicking **New Random Case** picks a new Seed and changes how busy the North, East, South, and West roads are.
- **What do `Average Cars Arriving/sec` mean?**
  They show how busy each road is. For instance, `0.25` means roughly 1 new car arrives every 4 seconds on average (about 15 cars per minute).
- **Why do the lights turn Yellow before switching?**
  Just like real roads, every switch includes a **3-second yellow phase** so the intersection clears safely before another direction turns green. (Only one road gets green at a time, following a 4-phase left-hand traffic cycle common in Indonesia.)
- **What is `DQN`?**
  *Deep Q-Network*—a type of AI trained through trial and error to look at the current queues and waiting times, then pick the best road to turn green next.
        """
    )

if st.session_state["running"]:
    time.sleep(0.35)
    st.rerun()