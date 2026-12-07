cat << 'EOF' > README.md
# 4-DOF Manipulator Null-Space Obstacle Avoidance (MECH 5390/6390)

This repository implements trajectory tracking and obstacle avoidance from scratch using only `numpy` and `matplotlib` (no ROS/ROS2 or external robotics libraries).

## Mathematical Overview
* **Forward Kinematics:** Space-frame Product of Exponentials (PoE) formula $T_{sb}(\theta) = e^{[S_1]\theta_1} e^{[S_2]\theta_2} e^{[S_3]\theta_3} e^{[S_4]\theta_4} M$ evaluated via Rodrigues' formula.
* **Basic Controller (Collision):** Uses the right pseudoinverse $\dot{\theta} = J^\dagger(\dot{p}_d + K_p e_p)$, which minimizes $\|\dot{\theta}\|_2$ without considering workspace obstacles.
* **Designed Controller (Clear):** Projects a repulsive potential gradient into the Jacobian nullspace $\mathcal{N}(J)$ via $\dot{\theta} = J^\dagger(\dot{p}_d + K_p e_p) + (I - J^\dagger J)\dot{\theta}_0$, allowing the elbow to dodge the obstacle without disturbing end-effector tracking.

## Setup & Execution on a Vanilla Ubuntu / WSL2 PC
```bash
# 1. Install Python 3 virtual environment tools
sudo apt update && sudo apt install -y python3 python3-venv python3-pip

# 2. Clone the repository and enter the directory
git clone [https://github.com/](https://github.com/)<YOUR_GITHUB_USERNAME>/robotics-obstacle-avoidance.git
cd robotics-obstacle-avoidance

# 3. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 4. Install dependencies and run the simulation
pip install -r requirements.txt
python3 main_simulation.py
