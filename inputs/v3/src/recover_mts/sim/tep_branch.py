"""Modified TEP Studio simulator research adapter, NOT a physical plant interface."""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from tep_studio import TennesseeEastmanProcess, RickerMultiLoopController

@dataclass
class Anchor:
    snapshot: object
    controller: object
    measurements: np.ndarray
    last_action: np.ndarray
    margins: dict
    time: float

class TEPBranch:
    def __init__(self,seed,dt=.005):
        self.dt=float(dt)
        self.sim=TennesseeEastmanProcess()
        self.meas,info=self.sim.reset(seed=float(seed))
        self.initial_action=info['implemented_action'].copy()
        self.last_action=self.initial_action.copy()
        self.margins=dict(info['constraint_margins'])
        self.controller=RickerMultiLoopController()
        self.controller.reset(self.meas,time=self.sim.time)
    def snapshot(self):
        return Anchor(self.sim.snapshot(),deepcopy(self.controller),self.meas.copy(),self.last_action.copy(),dict(self.margins),self.sim.time)
    def restore(self,anchor,policy='feedback'):
        self.sim.restore(anchor.snapshot)
        self.controller=deepcopy(anchor.controller)
        self.meas=anchor.measurements.copy()
        self.last_action=anchor.last_action.copy()
        self.margins=dict(anchor.margins)
        if policy=='restart':
            self.controller.reset(self.meas,time=self.sim.time)
        if abs(self.sim.time-anchor.time)>1e-9: raise RuntimeError('snapshot time mismatch')
    def run(self,steps,fault=0,policy='feedback'):
        if policy not in ('feedback','restart','hold'): raise ValueError(policy)
        if not (0<=fault<=28): raise ValueError('fault index')
        disturbances=np.zeros(28)
        if fault: disturbances[fault-1]=1.
        records=[]
        for _ in range(steps):
            action=self.last_action.copy() if policy=='hold' else self.controller.compute_action(self.meas,time=self.sim.time)[0]
            r=self.sim.advance(action,control_interval=self.dt,disturbances=disturbances)
            self.meas=r.measurements.copy()
            self.last_action=r.implemented_action.copy()
            self.margins=dict(r.constraint_margins)
            finite=bool(np.isfinite(self.meas).all() and np.isfinite(self.last_action).all() and np.isfinite(list(self.margins.values())).all())
            row=(self.meas.copy(),self.last_action.copy(),min(self.margins.values()),bool(r.shutdown_status['terminated']),finite,float(self.sim.time))
            records.append(row)
            if row[3] or not finite: break
        return records
