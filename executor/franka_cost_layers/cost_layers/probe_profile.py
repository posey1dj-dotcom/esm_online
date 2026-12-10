"""One profile for simulation and RealLoop; no hardware connection is created.
For simulation the actual RealLoop pressure methods are bound to the simulated
plant. Only the plant and force sensing differ. All Cost Specs use step_window.
Normal coordinates h=-n.dot(position) support both underside and top surfaces.
"""
import time,types
import numpy as np,mujoco
from cost_layers.real import RealLoop

def enable_probe(cl,n,point,contact_height,k_env=4000.):
 if not isinstance(cl,RealLoop):
  cl.force_on=True;cl.fault=None;cl.bias_hold=False;cl.press_air=False
  cl._txd3=mujoco.MjData(cl.m);cl.t0=time.perf_counter()
  cl.press_on=types.MethodType(RealLoop.press_on,cl)
  cl._press_step=types.MethodType(RealLoop._press_step,cl)
  cl.press_off=types.MethodType(RealLoop.press_off,cl)
  cl.exe.press_hook=cl._press_step
 cl.press_on(n=n,point=point,z_on=contact_height+.004,z_off=contact_height+.007,F_des=2.,k_env=k_env,d_min=0.,d_max=.004,
  mode='probe',settle=1.,F_touch=.8,probe_lim=.011,track_gain=1.,arm_s=.4,confirm_s=.06,k_cap=.002,slow_gain=0.)
 return {'mode':'probe','force_N':2.,'F_touch_N':.8,'k_env_N_m':k_env,'arm_s':.4,'confirm_s':.06,'track_gain':1.,'d_max_m':.004,
         'implementation':'cost_layers.real.RealLoop._press_step','normal_coordinate':'h=-n dot point'}
