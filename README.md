# Dynamic AI Traffic Light (DQN vs. Fixed Timing)

## Project Files
- app.py: Interactive Streamlit web demo (runs without SUMO)
- traffic_dqn_weights.pth: Trained PyTorch DQN model weights
- train.py / train_generalized.py: Deep Q-Network training scripts (PyTorch + SUMO TraCI)
- benchmark_random.py: 10-scenario unseen evaluation comparing Fixed-Time vs. AI DQN
- *.net.xml / *.sumocfg: SUMO 4-way left-hand traffic intersection files

## Run the Web Demo (No SUMO Required)
1. pip install -r requirements.txt
2. streamlit run app.py

## Run Training / SUMO Benchmark (Requires SUMO Installed)
1. Install SUMO and set SUMO_HOME
2. python train_generalized.py
