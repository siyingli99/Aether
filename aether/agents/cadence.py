"""Optional inference cadence, with causal transport of a planner's own forecast.

No speed target, route point or forecast beyond the original horizon is added.
Physics and tracking continue at their original rate between inference calls.
"""
from __future__ import annotations
import math
import numpy as np

from .base import Plan
from .tracker import rear_axle_reference


class PlanCadence:
    def __init__(self,period:float,physics_dt:float):
        if not np.isfinite(period) or period<physics_dt or not np.isclose(period/physics_dt,round(period/physics_dt),atol=1e-9,rtol=0):
            raise ValueError('Inference period must be a positive integer multiple of physics dt')
        self.period=float(period);self.time=None;self.world=None;self.dt=None;self.original=None

    def due(self,time:float) -> bool:
        return self.time is None or time-self.time>=self.period-1e-9

    def update(self,plan:Plan,origin,state,time:float):
        if not isinstance(plan,Plan):raise TypeError('Inference cadence currently requires waypoint plans')
        if not np.isfinite(plan.dt) or plan.dt<=0 or self.period>=len(plan.waypoints)*plan.dt:
            raise ValueError('Inference period must be shorter than the planner forecast')
        reference=rear_axle_reference(plan,origin)
        c,s=math.cos(state.yaw),math.sin(state.yaw)
        self.world=reference.copy()
        self.world[:,:2]=reference[:,:2]@np.array([[c,s],[-s,c]])+np.array([state.x,state.y])
        self.world[:,2]=np.unwrap(reference[:,2]+state.yaw)
        self.time=float(time);self.dt=float(plan.dt);self.original=plan

    def at(self,state,time:float) -> Plan:
        if self.time is None:raise RuntimeError('No causal forecast available')
        age=float(time)-self.time
        if age<0:raise ValueError('Cannot use a future forecast')
        times=np.arange(len(self.world))*self.dt
        remaining=int(np.floor((times[-1]-age+1e-9)/self.dt))
        if remaining<1:raise ValueError('Planner forecast expired; inference must run before reuse')
        query=age+np.arange(1,remaining+1)*self.dt
        if query[-1]>times[-1]+1e-9:raise ValueError('Forecast extrapolation is forbidden')
        world=np.column_stack([np.interp(query,times,self.world[:,i]) for i in range(3)])
        c,s=math.cos(state.yaw),math.sin(state.yaw)
        xy=(world[:,:2]-np.array([state.x,state.y]))@np.array([[c,-s],[s,c]])
        heading=world[:,2]-state.yaw
        return Plan(np.column_stack([xy,heading]),dt=self.dt,frame='rear_axle',axes='flu',
            extra={'has_heading':True,'transported_from_time':self.time,'forecast_age_s':age})
