import numpy as np
import Position, Control, RoboSub


class GSLQR():
    def __init__(self)
        self.obstacles = []
        self.x0 = Position()
        self.goal = Position()
        self.goal.x = self.goal.y = self.goal.z = 6
        self.robosub = RoboSub()

        self.Q = 2 * np.eye(12)
        self.R = 1 * np.eye(8)
        # can change this later
    
    def linearize_about(self, x_ref, u_ref):
        A_t, B_t = self.robosub.discrete_jacobians(x_ref, u_ref)
        x_next_ref = self.robosub.dynamics_model(x_ref, u_ref) + A_t @ x_ref + B_t @ u_ref

        return A_t, B_t, x_next_ref
    
    def state_to_vec(self, x: Position):
        return np.array([
            x.x, x.y, x.z,
            x.yaw, x.pitch, x.roll,
            x.v_x, x.v_y, x.v_z,
            x.v_yaw, x.v_pitch, x.v_roll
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
        cost = e.T * self.Q * e + u.T * self.R * u

        for obstacle in obstacles:
            lx, ly, lz, w, h, d = obstacle
            if x.x >= lx and x.y >= ly and x.z >= lz
                and x.x <= lx + w and x.y <= ly + h and x.z <= lz + d:
                cost += 3000

        return cost 
    
    def rollout_cost(self, X, U):
        J = 0.0
        goal = self.state_to_vec(self.goal)
        for i in range(X.shape[0]):
            x = self.state_to_vec(X[i])
            u = self.control_to_vec(U[i])
            J += self.cost_function(x, u, goal, self.obstacles)
        return J

    def gslqr(self, A, B, Q, R):



