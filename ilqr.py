import numpy as np
from kinematics import Position, Control, RoboSub 


class iLQR():
    def __init__(self):
        self.obstacles = []
        self.x0 = Position()
        self.goal = Position()
        self.goal.x = self.goal.y = self.goal.z = 12
        self.robosub = RoboSub()

        self.Q = np.diag([50, 50, 50, 1, 1, 1, 1, 10, 10, 10, 10, 10, 10])
        self.R = 50 * np.eye(8)
        # can change this later
    
    def linearize_about(self, x_ref, u_ref):
        A_t, B_t = self.robosub.compute_jacobians(x_ref, u_ref)
        A_t = A_t.detach().cpu().numpy()
        B_t = B_t.detach().cpu().numpy()
        
        x_vec = self.state_to_vec(x_ref)
        u_vec = self.control_to_vec(u_ref)
        pa = self.state_to_vec(self.robosub.dynamics_model(x_ref, u_ref))
        px = A_t @ x_vec
        pu = B_t @ u_vec
        # print(pa.shape, px.shape, pu.shape)
        x_next_ref = pa + px + pu
        x_next_ref = self.vec_to_state(x_next_ref)

        return A_t, B_t, x_next_ref
    
    def state_to_vec(self, x: Position):
        return np.array([
            x.x, x.y, x.z,
            x.q_x, x.q_y, x.q_z, x.q_w,
            x.v_x, x.v_y, x.v_z,
            x.omega_x, x.omega_y, x.omega_z
        ])

    def vec_to_state(self, x):
        return Position(*map(float, x))

    def control_to_vec(self, u: Control):
        return np.array([
            u.T_rt, u.T_lt, u.T_rb, u.T_lb,
            u.T_zrt, u.T_zlt, u.T_zrb, u.T_zlb
        ])
    
    def vec_to_control(self, u):
        return Control(*map(float, u))
    
    def cost_function(self, x, u, goal, obstacles):
        # want to penalize how far we are from the goal
        # penalize any obstacles
        # penalize thrust
        # ratio of state vs control cost is 2:1

        e = x - goal
        cost = e.T @ self.Q @ e + u.T @ self.R @ u

        for obstacle in obstacles:
            lx, ly, lz, w, h, d = obstacle
            if x.x >= lx and x.y >= ly and x.z >= lz and x.x <= lx + w and x.y <= ly + h and x.z <= lz + d:
                cost += 3000

        return cost 
    
    def rollout_cost(self, X, U):
        J = 0.0
        goal = self.state_to_vec(self.goal)
        for i in range(U.shape[0]):
            x = self.state_to_vec(X[i])
            u = self.control_to_vec(U[i])
            J += self.cost_function(x, u, goal, self.obstacles)
        return J

    def ilqr(self, X_init, U_init, max_iter=1000, tol=1e-3):
        X = X_init.copy()
        U = U_init.copy()
        
        for iteration in range(max_iter):
            # Step 1: Linearize dynamics around current trajectory
            A_list, B_list, x_next_list = [], [], []
            for t in range(len(U)):
                A, B, x_next = self.linearize_about(X[t], U[t])
                A_list.append(A)
                B_list.append(B)
                x_next_list.append(x_next)
            
            # Step 2: Backward pass
            V_x = self.Q @ (self.state_to_vec(X[-1]) - self.state_to_vec(self.goal))
            V_xx = self.Q.copy()
            
            k_list, K_list = [], []
            for t in reversed(range(len(U))):
                x = self.state_to_vec(X[t])
                u = self.control_to_vec(U[t])
                A = A_list[t]
                B = B_list[t]
                
                Q_x = self.Q @ (x - self.state_to_vec(self.goal)) + A.T @ V_x
                Q_u = self.R @ u + B.T @ V_x
                Q_xx = self.Q + A.T @ V_xx @ A
                Q_uu = self.R + B.T @ V_xx @ B
                Q_ux = B.T @ V_xx @ A
                

                # Gains
                k = -np.linalg.solve(Q_uu, Q_u)
                K = -np.linalg.solve(Q_uu, Q_ux)
                
                # Update value function
                V_x = Q_x + K.T @ Q_uu @ k + K.T @ Q_u + Q_ux.T @ k
                V_xx = Q_xx + K.T @ Q_uu @ K + K.T @ Q_ux + Q_ux.T @ K
                
                k_list.insert(0, k)
                K_list.insert(0, K)
            
            # Step 3: Forward pass
            X_new = [X[0]]
            U_new = []


            for t in range(len(U)):
                x_vec = self.state_to_vec(X_new[t])
                u_vec = self.control_to_vec(U[t])
                du = k_list[t] + K_list[t] @ (x_vec - self.state_to_vec(X[t]))
                u_new_vec = u_vec + du
                U_new.append(self.vec_to_control(u_new_vec))
                x_next_vec = self.state_to_vec(self.robosub.dynamics_model(X_new[t], U_new[t]))
                X_new.append(self.vec_to_state(x_next_vec))
            
            # Check convergence
            cost_old = self.rollout_cost(np.array(X), np.array(U))
            cost_new = self.rollout_cost(np.array(X_new), np.array(U_new))
            if abs(cost_old - cost_new) < tol:
                break
            
            X, U = X_new, U_new
        
        return X, U


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # needed for 3D plotting

def plot_trajectory(ilqr_solver, X_init, U_init):
    """
    Run iLQR and plot the resulting trajectory in 3D space.
    """
    # Run iLQR
    X_opt, U_opt = ilqr_solver.ilqr(X_init, U_init)
    
    # Extract positions
    xs = [x.x for x in X_opt]
    ys = [x.y for x in X_opt]
    zs = [x.z for x in X_opt]
    
    fig = plt.figure(figsize=(10,7))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectory
    ax.plot(xs, ys, zs, marker='o', color='b', label='iLQR path')
    
    # Plot start and goal
    ax.scatter(xs[0], ys[0], zs[0], color='g', s=100, label='Start')
    ax.scatter(ilqr_solver.goal.x, ilqr_solver.goal.y, ilqr_solver.goal.z,
               color='r', s=100, label='Goal')
    
    # Plot obstacles if any
    for obs in ilqr_solver.obstacles:
        lx, ly, lz, w, h, d = obs
        ax.bar3d(lx, ly, lz, w, h, d, alpha=0.3, color='gray')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('RoboSub iLQR Trajectory')
    ax.legend()
    plt.show()

ilqr_solver = iLQR()
robosub = RoboSub()

# Example usage
X_init = []  # 20-step initial guess

X_init.append(ilqr_solver.x0)
U_init = [Control() for _ in range(20)]
for _ in range(20):
    X_init.append(robosub.dynamics_model(X_init[-1], U_init[_]))

plot_trajectory(ilqr_solver, X_init, U_init)
