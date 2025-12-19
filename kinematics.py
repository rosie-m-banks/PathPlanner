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

        u = np.array([
            u.T_rt, u.T_lt, u.T_rb, u.T_lb,
            u.T_zrt, u.T_zlt, u.T_zrb, u.T_zlb
        ])

        u = np.clip(u, -5, 5)

        u = Control(*map(float, u))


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
        
        return x_pos
    
    def dynamics_torch(self, x, u):

        dt = self.dt

        pos = x[0:3]
        q   = x[3:7]
        v   = x[7:10]
        omeg = x[10:]

        T_rt, T_lt, T_rb, T_lb, T_zrt, T_zlt, T_zrb, T_zlb = u

        pos_new = pos + v * dt

        r_x = (T_rt + T_lt + T_rb + T_lb) * np.cos(np.pi / 4) / 4
        r_y = (-T_rt + T_lt - T_rb + T_lb) * np.cos(np.pi / 4) / 4
        r_z = (T_zlb + T_zlt + T_zrb + T_zrt) / 4


        v_body = torch.stack([r_x, r_y, r_z])

        R = self.quatHelper.quat_to_rot(q)
        v_world = R @ v_body

        omega = torch.stack([
            (T_zlt + T_zlb) - (T_zrt + T_zrb),
            (T_zrb + T_zlb) - (T_zrt + T_zlt),
            T_rt - T_lt - T_rb + T_lb
        ])

        omega_quat = torch.cat([omeg, torch.zeros(1, device=x.device)])
        q_dot = 0.5 * self.quatHelper.quat_mul(q, omega_quat)
        q_new = self.quatHelper.quat_normalize(q + q_dot * dt)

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

