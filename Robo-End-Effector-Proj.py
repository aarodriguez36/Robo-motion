import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ---------------------------------------------------------------------------
# Basic Lie Group & Skew-Symmetric Matrix Operators
# ---------------------------------------------------------------------------

def skew(w):
    """
    Constructs the 3x3 skew-symmetric matrix [w] in so(3) from a 3D vector w.
    Used to represent cross products as matrix-vector multiplication: [w]p = w x p.
    """
    return np.array([
        [0.0,   -w[2],  w[1]],
        [w[2],   0.0,  -w[0]],
        [-w[1],  w[0],  0.0]
    ], dtype=float)


def bracket(S):
    """
    Maps a 6x1 screw axis vector S = [omega; v] into its 4x4 matrix representation
    [S] in se(3), matching the bracket operator notation from forward kinematics.
    """
    S_matrix = np.zeros((4, 4), dtype=float)
    S_matrix[:3, :3] = skew(S[:3])
    S_matrix[:3, 3] = S[3:6]
    return S_matrix


def exp_so3(omega_hat, theta):
    """
    Computes the 3x3 rotation matrix R = exp([omega_hat]*theta) in SO(3)
    using Rodrigues' formula:
        R = I + sin(theta)*[w] + (1 - cos(theta))*[w]^2
    """
    w_mat = skew(omega_hat)
    w_mat_sq = w_mat @ w_mat
    return np.eye(3) + np.sin(theta) * w_mat + (1.0 - np.cos(theta)) * w_mat_sq


def exp_se3(S, theta):
    """
    Computes the 4x4 homogeneous transformation matrix T = exp([S]*theta) in SE(3)
    for a normalized screw axis S = [omega; v] and joint coordinate theta.
    """
    omega = S[:3]
    v = S[3:6]
    T = np.eye(4, dtype=float)

    # Check if the joint is prismatic (||omega|| == 0) or revolute (||omega|| == 1)
    if np.linalg.norm(omega) < 1e-10:
        T[:3, 3] = v * theta
    else:
        w_mat = skew(omega)
        w_mat_sq = w_mat @ w_mat
        R = exp_so3(omega, theta)
        G = (
            np.eye(3) * theta
            + (1.0 - np.cos(theta)) * w_mat
            + (theta - np.sin(theta)) * w_mat_sq
        )
        T[:3, :3] = R
        T[:3, 3] = G @ v

    return T


# ---------------------------------------------------------------------------
# 4-DOF (3R1P) Manipulator Kinematics (Product of Exponentials)
# ---------------------------------------------------------------------------

class FourDOFRobot:
    """
    4-DOF spatial manipulator (3 revolute joints + 1 prismatic joint) modeled via
    the space-frame Product of Exponentials (PoE) formula:
        T_sb(theta) = exp([S1]*th1) * exp([S2]*th2) * exp([S3]*th3) * exp([S4]*th4) * M
    """

    def __init__(self, L=0.25):
        self.L = L

        # Home configuration M = T_sb(0) when all joint variables theta_i = 0
        self.M = np.array([
            [0.0, 0.0, 1.0, 2.0 * L],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, L],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

        # Home configurations of key points along the kinematic chain for plotting
        # and checking link clearance against obstacles
        self.M_j1 = np.array([[1, 0, 0, 0.0],   [0, 1, 0, 0], [0, 0, 1, 2.0 * L], [0, 0, 0, 1]], dtype=float)
        self.M_j2 = np.array([[1, 0, 0, L],     [0, 1, 0, 0], [0, 0, 1, 2.0 * L], [0, 0, 0, 1]], dtype=float)
        self.M_j3 = np.array([[1, 0, 0, L],     [0, 1, 0, 0], [0, 0, 1, L],       [0, 0, 0, 1]], dtype=float)

        # Screw axes S_i = [omega_i; v_i] defined in the fixed space frame {s} at home.
        # For revolute joints, v_i = -omega_i x q_i = -[omega_i] * q_i.
        w1 = np.array([0.0, 0.0, -1.0])
        q1 = np.array([0.0, 0.0, 2.0 * L])
        s1 = np.concatenate([w1, -skew(w1) @ q1])

        w2 = np.array([0.0, -1.0, 0.0])
        q2 = np.array([L, 0.0, 2.0 * L])
        s2 = np.concatenate([w2, -skew(w2) @ q2])

        w3 = np.array([-1.0, 0.0, 0.0])
        q3 = np.array([L, 0.0, L])
        s3 = np.concatenate([w3, -skew(w3) @ q3])

        # Joint 4 is prismatic along +x_s in the home configuration
        w4 = np.array([0.0, 0.0, 0.0])
        v4 = np.array([1.0, 0.0, 0.0])
        s4 = np.concatenate([w4, v4])

        self.S = [s1, s2, s3, s4]
        self.n = 4

    def forwardkin_mtxExp(self, theta):
        """
        Evaluates forward kinematics using matrix exponentials and returns:
          - T_sb: 4x4 end-effector pose in space frame {s}
          - pts:  (6, 3) array of link vertices from base origin to end-effector
        """
        E1 = exp_se3(self.S[0], theta[0])
        E2 = exp_se3(self.S[1], theta[1])
        E3 = exp_se3(self.S[2], theta[2])
        E4 = exp_se3(self.S[3], theta[3])

        T1 = E1
        T2 = T1 @ E2
        T3 = T2 @ E3
        T4 = T3 @ E4

        p0 = np.array([0.0, 0.0, 0.0])
        p1 = (T1 @ self.M_j1)[:3, 3]
        p2 = (T2 @ self.M_j2)[:3, 3]
        p3 = (T3 @ self.M_j3)[:3, 3]
        T_sb = T4 @ self.M
        p_ee = T_sb[:3, 3]

        pts = np.vstack([p0, p1, p2, p3, p_ee])
        return T_sb, pts

    def point_jacobian(self, theta, link_index, alpha=1.0):
        """
        Computes the 3x4 translational Jacobian J_p(theta) = dp/dtheta for a point
        located fraction `alpha` along link `link_index`.

        Using the spatial twist relation v_s = p_dot + omega_s x (-p), a unit joint
        velocity theta_dot_i produces a spatial screw S'_i = [w'_i; v'_i] at the
        current configuration, giving point velocity:
            p_dot = w'_i x p + v'_i = [w'_i] * p + v'_i
        """
        _, pts = self.forwardkin_mtxExp(theta)
        p_target = (1.0 - alpha) * pts[link_index] + alpha * pts[link_index + 1]

        J_p = np.zeros((3, self.n), dtype=float)
        T_prev = np.eye(4, dtype=float)

        # Only joints upstream of `link_index` affect the target point
        active_joints = min(link_index, self.n)
        for i in range(active_joints):
            R_prev = T_prev[:3, :3]
            p_prev = T_prev[:3, 3]

            w_home = self.S[i][:3]
            v_home = self.S[i][3:6]

            # Express joint screw axis in current space frame coordinates
            w_curr = R_prev @ w_home
            v_curr = R_prev @ v_home + skew(p_prev) @ w_curr

            # Linear velocity contribution at p_target
            J_p[:, i] = skew(w_curr) @ p_target + v_curr

            T_prev = T_prev @ exp_se3(self.S[i], theta[i])

        return J_p


# ---------------------------------------------------------------------------
# Obstacle Geometry & Analytical Repulsive Potential Gradient
# ---------------------------------------------------------------------------

def compute_clearance(pts, obs_center, obs_radius, link_radius=0.022):
    """
    Computes the minimum surface-to-surface distance (in meters) between the
    robot links and the spherical obstacle. Negative values mean collision.
    """
    min_clear = np.inf
    for k in range(len(pts) - 1):
        for alpha in np.linspace(0.0, 1.0, 15):
            p = (1.0 - alpha) * pts[k] + alpha * pts[k + 1]
            dist = np.linalg.norm(p - obs_center) - (obs_radius + link_radius)
            if dist < min_clear:
                min_clear = dist
    return min_clear


def repulsive_potential_gradient(robot, theta, obs_center, obs_radius,
                                 d_influence=0.16, link_radius=0.022):
    """
    Computes the analytical gradient grad_theta U(theta) in R^4 of a smooth
    repulsive potential field U(theta).

    For each sampled point p_k(theta) on the moving links, if its clearance d_k
    is below d_influence, the potential is:
        U_k = 0.5 * (1/d_k - 1/d_influence)^2
    By the chain rule:
        grad_theta U_k = J_k(theta)^T * grad_p U_k
    where J_k(theta) is the 3x4 point Jacobian of p_k.
    """
    _, pts = robot.forwardkin_mtxExp(theta)
    grad_theta = np.zeros(robot.n, dtype=float)

    # Check moving links (indices 1, 2, 3 correspond to upper arm, forearm, wrist)
    for link_idx in [1, 2, 3]:
        for alpha in [0.25, 0.5, 0.75, 1.0]:
            p_k = (1.0 - alpha) * pts[link_idx] + alpha * pts[link_idx + 1]
            diff = p_k - obs_center
            dist_center = np.linalg.norm(diff)
            clearance = dist_center - (obs_radius + link_radius)

            if clearance < d_influence:
                d_eff = max(clearance, 0.004)
                n_hat = diff / (dist_center + 1e-12)  # Unit vector away from obstacle

                # Partial derivative dU / dp_k
                dU_dd = -(1.0 / d_eff - 1.0 / d_influence) * (1.0 / (d_eff ** 2))
                grad_p = dU_dd * n_hat

                # Map Cartesian gradient to joint space via J_k^T
                J_k = robot.point_jacobian(theta, link_idx, alpha)
                grad_theta += J_k.T @ grad_p

    return grad_theta


# ---------------------------------------------------------------------------
# Controllers: Basic Pseudoinverse vs. Null-Space Obstacle Avoidance
# ---------------------------------------------------------------------------

def basic_pseudoinverse_controller(robot, theta, p_des, v_des, Kp=10.0):
    """
    Basic Resolved-Rate Controller using the Right Pseudoinverse:
        theta_dot = J^+ * (v_des + Kp * (p_des - p_curr))
    where J^+ = J^T * (J * J^T + lambda^2 * I)^(-1).

    This minimizes ||theta_dot||_2 at every step without considering the obstacle,
    causing the intermediate links to sweep directly through the obstacle.
    """
    T_sb, _ = robot.forwardkin_mtxExp(theta)
    p_curr = T_sb[:3, 3]
    err = p_des - p_curr

    # End-effector Jacobian (link_index=3, alpha=1.0)
    J = robot.point_jacobian(theta, link_index=3, alpha=1.0)
    lam = 0.01
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(3))

    return J_pinv @ (v_des + Kp * err)


def nullspace_avoidance_controller(robot, theta, p_des, v_des,
                                   obs_center, obs_radius, Kp=10.0, k_null=0.05):
    """
    Designed Controller exploiting the Nullspace N(J) of the 3x4 Jacobian:
        theta_dot = J^+ * (v_des + Kp * err) + (I - J^+ * J) * theta_dot_0

    Because (I - J^+ * J) projects theta_dot_0 = -k_null * grad_theta U(theta)
    onto N(J) = {x : J*x = 0}, the self-motion pushes the elbow away from the
    obstacle while producing zero first-order error at the end-effector.
    """
    T_sb, _ = robot.forwardkin_mtxExp(theta)
    p_curr = T_sb[:3, 3]
    err = p_des - p_curr

    J = robot.point_jacobian(theta, link_index=3, alpha=1.0)
    lam = 0.01
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(3))

    # Primary task: end-effector trajectory tracking
    theta_dot_primary = J_pinv @ (v_des + Kp * err)

    # Secondary task: obstacle repulsion projected into N(J)
    P_null = np.eye(robot.n) - (J_pinv @ J)
    grad_U = repulsive_potential_gradient(robot, theta, obs_center, obs_radius)
    theta_dot_0 = -k_null * grad_U

    return theta_dot_primary + (P_null @ theta_dot_0)


# ---------------------------------------------------------------------------
# Trajectory Generation, Simulation & Visualization
# ---------------------------------------------------------------------------

def smooth_trajectory(t, T_total, p_A, p_B):
    """
    Generates a smooth straight-line path p_des(t) and velocity v_des(t)
    from Point A to Point B using a quintic time-scaling polynomial.
    """
    tau = np.clip(t / T_total, 0.0, 1.0)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    s_dot = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T_total

    p_des = p_A + s * (p_B - p_A)
    v_des = s_dot * (p_B - p_A)
    return p_des, v_des


def draw_obstacle(ax, center, radius):
    u, v = np.mgrid[0:2*np.pi:24j, 0:np.pi:16j]
    x = center[0] + radius * np.cos(u) * np.sin(v)
    y = center[1] + radius * np.sin(u) * np.sin(v)
    z = center[2] + radius * np.cos(v)
    ax.plot_surface(x, y, z, color="darkorange", alpha=0.75, linewidth=0)


def main():
    robot = FourDOFRobot(L=0.25)

    # Start at a non-singular initial configuration defining Point A
    theta_init = np.array([-0.50, 0.35, -0.45, 0.05], dtype=float)
    T_A, _ = robot.forwardkin_mtxExp(theta_init)
    p_A = T_A[:3, 3].copy()

    # Target Point B across the workspace
    p_B = np.array([0.45, 0.35, 0.22], dtype=float)

    # Spherical obstacle positioned along the forearm's natural sweep path
    obs_center = np.array([0.27, 0.08, 0.34], dtype=float)
    obs_radius = 0.075

    T_total = 6.0
    dt = 0.02
    time_vec = np.arange(0.0, T_total + dt, dt)

    th_basic = theta_init.copy()
    th_design = theta_init.copy()

    log = {
        "t": time_vec,
        "pts_basic": [], "ee_basic": [], "clear_basic": [], "err_basic": [],
        "pts_design": [], "ee_design": [], "clear_design": [], "err_design": [],
    }

    for t in time_vec:
        p_des, v_des = smooth_trajectory(t, T_total, p_A, p_B)

        # 1. Basic Controller Step
        T_b, pts_b = robot.forwardkin_mtxExp(th_basic)
        clear_b = compute_clearance(pts_b, obs_center, obs_radius) * 1000.0
        err_b = np.linalg.norm(p_des - T_b[:3, 3]) * 1000.0
        log["pts_basic"].append(pts_b)
        log["ee_basic"].append(T_b[:3, 3])
        log["clear_basic"].append(clear_b)
        log["err_basic"].append(err_b)

        th_basic += basic_pseudoinverse_controller(robot, th_basic, p_des, v_des) * dt

        # 2. Designed Null-Space Controller Step
        T_d, pts_d = robot.forwardkin_mtxExp(th_design)
        clear_d = compute_clearance(pts_d, obs_center, obs_radius) * 1000.0
        err_d = np.linalg.norm(p_des - T_d[:3, 3]) * 1000.0
        log["pts_design"].append(pts_d)
        log["ee_design"].append(T_d[:3, 3])
        log["clear_design"].append(clear_d)
        log["err_design"].append(err_d)

        th_design += nullspace_avoidance_controller(
            robot, th_design, p_des, v_des, obs_center, obs_radius
        ) * dt

    for key in log:
        log[key] = np.array(log[key])

    print(f"Basic Controller Minimum Clearance:    {np.min(log['clear_basic']):.2f} mm")
    print(f"Designed Controller Minimum Clearance: {np.min(log['clear_design']):.2f} mm")
    print(f"Designed Controller Max EE Error:      {np.max(log['err_design']):.3f} mm")

    # Save quantitative plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(log["t"], log["clear_basic"], "r--", lw=2, label="Basic Controller")
    ax1.plot(log["t"], log["clear_design"], "b-", lw=2, label="Designed Controller (Null-Space)")
    ax1.axhline(0.0, color="k", ls=":", lw=1.2, label="Collision Threshold (0 mm)")
    ax1.set_title("Minimum Link-to-Obstacle Clearance")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Clearance (mm)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(log["t"], log["err_basic"], "r--", lw=2, label="Basic Controller")
    ax2.plot(log["t"], log["err_design"], "b-", lw=2, label="Designed Controller (Null-Space)")
    ax2.set_title("End-Effector Tracking Error ||p_des - p_actual||")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Error (mm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("clearance_and_error_plots.png", dpi=200)
    plt.close()

    # Animation 1: Side-by-side comparison
    fig = plt.figure(figsize=(13, 6))
    ax_left = fig.add_subplot(121, projection="3d")
    ax_right = fig.add_subplot(122, projection="3d")
    frames = range(0, len(time_vec), 4)

    def update_comparison(idx):
        for ax, p_key, ee_key, c_key, title in [
            (ax_left, "pts_basic", "ee_basic", "clear_basic", "Basic Controller"),
            (ax_right, "pts_design", "ee_design", "clear_design", "Designed Controller"),
        ]:
            ax.cla()
            draw_obstacle(ax, obs_center, obs_radius)
            ax.plot([p_A[0], p_B[0]], [p_A[1], p_B[1]], [p_A[2], p_B[2]], "k--", lw=1.5, label="Desired Path")
            ax.scatter(*p_A, color="limegreen", s=60, label="Point A")
            ax.scatter(*p_B, color="magenta", marker="D", s=60, label="Point B")

            traj = log[ee_key][:idx + 1]
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], "b-", lw=2, label="Actual EE Path")

            pts = log[p_key][idx]
            c_val = log[c_key][idx]
            status = "COLLISION" if c_val < 0 else "CLEAR"
            color = "crimson" if c_val < 0 else "steelblue"

            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o",
                    color=color, lw=6, markersize=7, markerfacecolor="white")
            ax.set_xlim([-0.15, 0.70])
            ax.set_ylim([-0.35, 0.50])
            ax.set_zlim([0.0, 0.70])
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.view_init(elev=22, azim=-45)
            ax.set_title(
                f"{title}\nt = {log['t'][idx]:.2f} s | clearance = {c_val:.1f} mm | {status}",
                fontsize=10, fontweight="bold",
                color=("darkred" if c_val < 0 else "darkgreen")
            )
            if idx == 0:
                ax.legend(loc="upper left", fontsize=7)

    anim1 = FuncAnimation(fig, update_comparison, frames=frames, interval=50)
    anim1.save("comparison_basic_vs_designed.gif", writer=PillowWriter(fps=20))
    plt.close()

    # Animation 2: Multiple viewpoints of the designed controller
    fig2 = plt.figure(figsize=(15, 5))
    viewpoints = [
        (fig2.add_subplot(131, projection="3d"), 22, -45, "Isometric View"),
        (fig2.add_subplot(132, projection="3d"), 88, -90, "Top View (X-Y Plane)"),
        (fig2.add_subplot(133, projection="3d"), 5,  -90, "Side View (X-Z Plane)"),
    ]

    def update_multiview(idx):
        pts = log["pts_design"][idx]
        traj = log["ee_design"][:idx + 1]
        c_val = log["clear_design"][idx]
        for ax, elev, azim, label in viewpoints:
            ax.cla()
            draw_obstacle(ax, obs_center, obs_radius)
            ax.plot([p_A[0], p_B[0]], [p_A[1], p_B[1]], [p_A[2], p_B[2]], "k--", lw=1.5)
            ax.scatter(*p_A, color="limegreen", s=50)
            ax.scatter(*p_B, color="magenta", marker="D", s=50)
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], "b-", lw=2)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o",
                    color="steelblue", lw=5, markersize=6, markerfacecolor="white")
            ax.set_xlim([-0.15, 0.70])
            ax.set_ylim([-0.35, 0.50])
            ax.set_zlim([0.0, 0.70])
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.view_init(elev=elev, azim=azim)
            ax.set_title(f"{label}\nt = {log['t'][idx]:.2f} s | clearance = {c_val:.1f} mm", fontsize=9)

    anim2 = FuncAnimation(fig2, update_multiview, frames=frames, interval=50)
    anim2.save("designed_multiview.gif", writer=PillowWriter(fps=20))
    plt.close()


if __name__ == "__main__":
    main()
    