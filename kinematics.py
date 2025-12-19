from dataclasses import dataclass
import torch
from torch.func import jacrev
import numpy as np

@dataclass
class Position():
    """Point in 3D space"""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    q_x: float = 0.0
    q_y: float = 0.0
    q_z: float = 0.0
    q_w: float = 1.0

    v_x: float = 0.0
    v_y: float = 0.0
    v_z: float = 0.0

    omega_x: float = 0.0
    omega_y: float = 0.0
    omega_z: float = 0.0

@dataclass
class Control():
    """Thrust"""
    T_rt: float = 0.0
    T_lt: float = 0.0
    T_rb: float = 0.0
    T_lb: float = 0.0

    T_zrt: float = 0.0
    T_zlt: float = 0.0
    T_zrb: float = 0.0
    T_zlb: float = 0.0

class Quaternion():
    def quat_mul(self, q, r):
        # q, r: (..., 4)
        x1, y1, z1, w1 = q.unbind(-1)
        x2, y2, z2, w2 = r.unbind(-1)

        return torch.stack([
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2
        ], dim=-1)


    def quat_normalize(self, q):
        return q / torch.linalg.norm(q, dim=-1, keepdim=True)


    def quat_to_rot(self, q):
        # q: (..., 4) [x,y,z,w]
        x, y, z, w = q.unbind(-1)

        R = torch.stack([
            1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w),
            2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w),
            2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)
        ], dim=-1)

        return R.reshape(3, 3)


    def dR_dq(self, q):
        x, y, z, w = q

        dRdx = 2 * np.array([
            [0,  y,  z],
            [y, -2*x, -w],
            [z,  w, -2*x]
        ])

        dRdy = 2 * np.array([
            [-2*y,  x,  w],
            [ x,   0,  z],
            [-w,   z, -2*y]
        ])

        dRdz = 2 * np.array([
            [-2*z, -w,  x],
            [ w, -2*z,  y],
            [ x,  y,   0]
        ])

        dRdw = 2 * np.array([
            [0, -z,  y],
            [z,  0, -x],
            [-y, x,  0]
        ])

        return dRdx, dRdy, dRdz, dRdw



class RoboSub(): 
    def __init__(self):
        self.dt = 0.1 # in seconds
        self.quatHelper = Quaternion()

    def dynamics_model(self, x, u):

        x_val = torch.tensor([
            x.x, x.y, x.z,
            x.q_x, x.q_y, x.q_z, x.q_w,
            x.v_x, x.v_y, x.v_z,
            x.omega_x, x.omega_y, x.omega_z
        ], dtype=torch.float32)

        u_val = torch.tensor([
            u.T_rt, u.T_lt, u.T_rb, u.T_lb,
            u.T_zrt, u.T_zlt, u.T_zrb, u.T_zlb
        ], dtype=torch.float32)

        x = x_val
        u = u_val

        ans = self.dynamics_torch(x, u)

        x_pos = Position(*ans.detach().cpu().tolist())
        print(x_pos)
        return x_pos

        newX = Position()
        newX.x = x.x + x.v_x * self.dt
        newX.y = x.y + x.v_y * self.dt
        newX.z = x.z + x.v_z * self.dt
        
        r_x, r_y, r_z = self.body_frame_velocities(u)

        q = np.array([x.q_x, x.q_y, x.q_z, x.q_w])
        R = self.quatHelper.quat_to_rot(q)

        v_world = R @ np.array([r_x, r_y, r_z])

        newX.v_x = v_world[0]
        newX.v_y = v_world[1]
        newX.v_z = v_world[2]

        newX.omega_z = u.T_rt - u.T_lt - u.T_rb + u.T_lb
        newX.omega_y = (u.T_zrb + u.T_zlb) - (u.T_zrt + u.T_zlt)
        newX.omega_x = (u.T_zlt + u.T_zlb) - (u.T_zrt + u.T_zrb)

        omega_quat = np.array([newX.omega_x, newX.omega_y, newX.omega_z, 0.0])
        q_dot = 0.5 * self.quatHelper.quat_mul(q, omega_quat)

        q_new = q + q_dot * self.dt
        q_new = self.quatHelper.quat_normalize(q_new)

        newX.q_x, newX.q_y, newX.q_z, newX.q_w = q_new

        return newX
    
    def body_frame_velocities(self, u):
        r_x = (u.T_rt + u.T_lt + u.T_rb + u.T_lb) * np.cos(np.pi / 4) / 4
        r_y = (-u.T_rt + u.T_lt - u.T_rb + u.T_lb) * np.cos(np.pi / 4) / 4
        r_z = (u.T_zlb + u.T_zlt + u.T_zrb + u.T_zrt) / 4

        return r_x, r_y, r_z
    
    def A_jacobian(self, x, u):
        A = np.zeros((13, 13))

        # --- Position wrt position ---
        A[0:3, 0:3] = np.eye(3)

        # --- Position wrt velocity ---
        A[0:3, 7:10] = np.eye(3) * self.dt

        # --- Velocity wrt quaternion ---
        q = np.array([x.q_x, x.q_y, x.q_z, x.q_w])
        r = np.array(self.body_frame_velocities(u))
        dRdx, dRdy, dRdz, dRdw = self.quatHelper.dR_dq(q)

        A[7:10, 3] = dRdx @ r
        A[7:10, 4] = dRdy @ r
        A[7:10, 5] = dRdz @ r
        A[7:10, 6] = dRdw @ r

        # --- Quaternion wrt quaternion ---
        wx, wy, wz = x.omega_x, x.omega_y, x.omega_z

        Omega = np.array([
            [0, -wx, -wy, -wz],
            [wx,  0,  wz, -wy],
            [wy, -wz,  0,  wx],
            [wz,  wy, -wx,  0]
        ])

        A[3:7, 3:7] = np.eye(4) + 0.5 * Omega * self.dt

        # --- Quaternion wrt angular velocity ---
        qx, qy, qz, qw = q

        A_qw = 0.5 * self.dt * np.array([
            [-qx, -qy, -qz],
            [ qw, -qz,  qy],
            [ qz,  qw, -qx],
            [-qy,  qx,  qw]
        ])

        A[3:7, 10:13] = A_qw

        # --- Angular velocity wrt angular velocity ---
        # ω is directly overwritten → no dependence on previous ω

        return A

    
    def B_jacobian(self, x, u):
        B = np.zeros((13, 8))

        q = np.array([x.q_x, x.q_y, x.q_z, x.q_w])
        R = self.quatHelper.quat_to_rot(q)

        c = np.cos(np.pi / 4) / 4

        # --- Body velocity derivatives ---
        dr = [
            np.array([ c, -c, 0]),  # T_rt
            np.array([ c,  c, 0]),  # T_lt
            np.array([ c, -c, 0]),  # T_rb
            np.array([ c,  c, 0]),  # T_lb
            np.array([0, 0, 0]),    # T_zrt
            np.array([0, 0, 0]),    # T_zlt
            np.array([0, 0, 0]),    # T_zrb
            np.array([0, 0, 0])     # T_zlb
        ]

        dr[4][2] = 1/4
        dr[5][2] = 1/4
        dr[6][2] = 1/4
        dr[7][2] = 1/4

        # --- Velocity wrt thrust ---
        for i in range(8):
            B[7:10, i] = R @ dr[i]

        # --- Angular velocity wrt thrust ---
        B[10, :] = [0, 0, 0, 0, -1,  1, -1,  1]  # ωx
        B[11, :] = [0, 0, 0, 0, -1, -1,  1,  1]  # ωy
        B[12, :] = [1, -1, -1,  1,  0,  0,  0,  0]  # ωz

        # --- Quaternion wrt thrust (chain rule) ---
        qx, qy, qz, qw = q

        dq_domega = 0.5 * self.dt * np.array([
            [-qx, -qy, -qz],
            [ qw, -qz,  qy],
            [ qz,  qw, -qx],
            [-qy,  qx,  qw]
        ])

        B[3:7, :] = dq_domega @ B[10:13, :]

        return B
    
    def discrete_jacobians(self, x, u):
        A = self.A_jacobian(x, u)
        B = self.B_jacobian(x, u)

        return A, B
    
    def dynamics_torch(self, x, u):

        dt = self.dt

        # --- unpack state ---
        pos = x[0:3]
        q   = x[3:7]
        v   = x[7:10]

        # --- unpack control ---
        T_rt, T_lt, T_rb, T_lb, T_zrt, T_zlt, T_zrb, T_zlb = u

        # --- position update ---
        pos_new = pos + v * dt

        # --- body-frame velocities ---
        r_x = T_rt + T_lt + T_rb + T_lb
        r_y = 0.0 * r_x  # adjust if needed
        r_z = 0.0 * r_x

        v_body = torch.stack([r_x, r_y, r_z])

        # --- rotate to world frame ---
        R = self.quatHelper.quat_to_rot(q)
        v_world = R @ v_body

        # --- angular velocities ---
        omega = torch.stack([
            (T_zlt + T_zlb) - (T_zrt + T_zrb),
            (T_zrb + T_zlb) - (T_zrt + T_zlt),
            T_rt - T_lt - T_rb + T_lb
        ])

        # --- quaternion integration ---
        omega_quat = torch.cat([omega, torch.zeros(1, device=x.device)])
        q_dot = 0.5 * self.quatHelper.quat_mul(q, omega_quat)
        q_new = self.quatHelper.quat_normalize(q + q_dot * dt)

        # --- assemble new state ---
        x_new = torch.cat([
            pos_new,
            q_new,
            v_world,
            omega
        ])

        return x_new

    
    def compute_jacobians(self, x, u):
        x = torch.tensor([
            x.x, x.y, x.z,
            x.q_x, x.q_y, x.q_z, x.q_w,
            x.v_x, x.v_y, x.v_z,
            x.omega_x, x.omega_y, x.omega_z
        ], dtype=torch.float32)

        u = torch.tensor([
            u.T_rt, u.T_lt, u.T_rb, u.T_lb,
            u.T_zrt, u.T_zlt, u.T_zrb, u.T_zlb
        ], dtype=torch.float32)

        A = jacrev(self.dynamics_torch, argnums=0)(x, u)
        B = jacrev(self.dynamics_torch, argnums=1)(x, u)
        return A, B

