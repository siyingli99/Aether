"""Causal body heave driven by the supporting road, preserving constant grades."""
import math


class BaseExcitedHeave:
    def __init__(self,omega=9.):
        self.omega=float(omega);self.height=0.;self.rate=0.;self.previous=0.

    def reset(self,height,rate=0.):
        self.height=self.previous=float(height);self.rate=float(rate)

    def step(self,height,dt):
        if dt<=0:raise ValueError('Positive heave timestep required')
        height=float(height);velocity=(height-self.previous)/dt
        if self.omega<=0:
            self.height=height;self.rate=velocity
        else:
            # z'' +2w(z'-road') +w²(z-road)=0. During one linear road
            # segment the relative state has an exact critically damped
            # solution. Including road velocity avoids artificial grade lag.
            error=self.height-self.previous;relative_rate=self.rate-velocity
            c=relative_rate+self.omega*error;decay=math.exp(-self.omega*dt)
            self.height=height+(error+c*dt)*decay
            self.rate=velocity+(relative_rate-self.omega*c*dt)*decay
        self.previous=height
        return self.height
