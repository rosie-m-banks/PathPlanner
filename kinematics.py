from dataclasses import dataclass
import numpy as np

@dataclass
class Position():
    """Point in 3D space"""
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    v_x: float
    v_y: float
    v_z: float
    v_yaw: float
    v_pitch: float
    v_roll: float

@dataclass
class Control():
    """Thrust"""
    T_rt: float
    T_lt: float
    T_rb: float
    T_lb: float
    T_zrt: float
    T_zlt: float
    T_zrb: float
    T_zlb: float

class RoboSub(): 
    def __init__(self):
        self.dt = 0.1 # in seconds

    def dynamics_model(self, x, u):
        newX = Position()
        newX.x = x.x + x.v_x * self.dt
        newX.y = x.y + x.v_y * self.dt
        newX.z = x.z + x.v_z * self.dt
        newX.yaw = x.yaw + x.v_yaw * self.dt
        newX.pitch = x.pitch + x.v_pitch * self.dt
        newX.roll = x.roll + x.v_roll * self.dt
        
        r_x, r_y, r_z = self.body_frame_velocities(u)

        cy = np.cos(x.yaw)
        sy = np.sin(x.yaw)
        cp = np.cos(x.pitch)
        sp = np.sin(x.pitch)
        cr = np.cos(x.roll)
        sr = np.sin(x.roll)

        newX.v_x = r_x * (cy * cp) + r_y * (cy * sp * sr - sy * cr) + r_z * (cy * sp * cr + sy * sr)
        newX.v_y = r_x * (sy * cp) + r_y * (sy * sp * sr + cy * cr) + r_z * (sy * sp * cr - cy * sr)
        newX.v_z = r_x * (-sp)     + r_y * (cp * sr)                + r_z * (cp * cr)


        newX.v_yaw = u.T_rt - u.T_lt - u.T_rb + u.T_lb
        newX.v_pitch = (u.T_zrb + u.T_zlb) - (u.T_zrt + u.T_zlt)
        newX.v_roll = (u.T_zlt + u.T_zlb) - (u.T_zrt + u.T_zrb)

        return newX
    
    def body_frame_velocities(self, u):
        r_x = (u.T_rt + u.T_lt + u.T_rb + u.T_lb) * np.cos(np.pi / 4) / 4
        r_y = (-u.T_rt + u.T_lt - u.T_rb + u.T_lb) * np.cos(np.pi / 4) / 4
        r_z = (u.T_zlb + u.T_zlt + u.T_zrb + u.T_zrt) / 4

        return r_x, r_y, r_z
    
    def A_jacobian(self, x, u):
        r_x, r_y, r_z = self.body_frame_velocities(u)
        
        cy = np.cos(x.yaw)
        sy = np.sin(x.yaw)
        cp = np.cos(x.pitch)
        sp = np.sin(x.pitch)
        cr = np.cos(x.roll)
        sr = np.sin(x.roll)

        dv_dyaw = np.array([
            -r_x*cp*sy + r_y*(sr*sp*sy + cr*cy) + r_z*(cr*sp*sy - sr*cy),
            r_x*cp*cy + r_y*(sr*sp*cy - cr*sy) + r_z*(cr*sp*cy + sr*sy),
            0  
        ])

        dv_dpitch = np.array([
            -r_x*sp*cy + r_y*sr*cp*cy + r_z*cr*cp*cy,
            -r_x*sp*sy + r_y*sr*cp*sy + r_z*cr*cp*sy,
            -r_x*cp + r_y*sr*-sp + r_z*cr*-sp 
        ])

        dv_droll = np.array([
            r_y*(cr*sp*sy - sr*cy) + r_z*(-sr*sp*sy - cr*cy),
            r_y*(cr*sp*cy + sr*sy) + r_z*(-sr*sp*cy + cr*sy),
            r_y*(cp*cr) + r_z*(-cp*sr) 
        ])


        return np.array([
            [1, 0, 0, 0, 0, 0, self.dt, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, self.dt, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, self.dt, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, self.dt, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, self.dt, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, self.dt],
            [0, 0, 0, dv_dyaw[0], dv_dpitch[0], dv_droll[0], 0, 0, 0, 0, 0, 0],
            [0, 0, 0, dv_dyaw[1], dv_dpitch[1], dv_droll[1], 0, 0, 0, 0, 0, 0],
            [0, 0, 0, dv_dyaw[2], dv_dpitch[2], dv_droll[2], 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ])
    
    def B_jacobian(self, x, u):

        c = np.cos(np.pi / 4) / 4
        cy = np.cos(x.yaw)
        sy = np.sin(x.yaw)
        cp = np.cos(x.pitch)
        sp = np.sin(x.pitch)
        cr = np.cos(x.roll)
        sr = np.sin(x.roll)

        dv_T_rt = np.array([ c*cy*cp + -c*(cy*sp*sr - sy*cr),
                            c*sy*cp + -c*(sy*sp*sr + cy*cr),
                            -c*sp + 0 ])
        dv_T_lt = np.array([ c*cy*cp + c*(cy*sp*sr - sy*cr),
                            c*sy*cp + c*(sy*sp*sr + cy*cr),
                            -c*sp + 0 ])
        dv_T_rb = np.array([ c*cy*cp + -c*(cy*sp*sr - sy*cr),
                            c*sy*cp + -c*(sy*sp*sr + cy*cr),
                            -c*sp + 0 ])
        dv_T_lb = np.array([ c*cy*cp + c*(cy*sp*sr - sy*cr),
                            c*sy*cp + c*(sy*sp*sr + cy*cr),
                            -c*sp + 0 ])

        dv_T_zrt = np.array([ cy*sp*cr + sy*sr,
                            sy*sp*cr - cy*sr,
                            cp*cr ])
        dv_T_zlt = np.array([ cy*sp*cr + sy*sr,
                            sy*sp*cr - cy*sr,
                            cp*cr ])
        dv_T_zrb = np.array([ cy*sp*cr + sy*sr,
                            sy*sp*cr - cy*sr,
                            cp*cr ])
        dv_T_zlb = np.array([ cy*sp*cr + sy*sr,
                            sy*sp*cr - cy*sr,
                            cp*cr ])


        return np.array([
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [dv_T_rt[0], dv_T_lt[0], dv_T_rb[0], dv_T_lb[0], dv_T_zrt[0], dv_T_zlt[0], dv_T_zrb[0], dv_T_zlb[0]],
            [dv_T_rt[1], dv_T_lt[1], dv_T_rb[1], dv_T_lb[1], dv_T_zrt[1], dv_T_zlt[1], dv_T_zrb[1], dv_T_zlb[1]],
            [dv_T_rt[2], dv_T_lt[2], dv_T_rb[2], dv_T_lb[2], dv_T_zrt[2], dv_T_zlt[2], dv_T_zrb[2], dv_T_zlb[2]],
            [1, -1, -1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, -1, -1, 1, 1],
            [0, 0, 0, 0, -1, 1, -1, 1]
        ])



        
