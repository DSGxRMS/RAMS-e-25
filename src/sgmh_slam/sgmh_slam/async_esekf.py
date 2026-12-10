"""Asynchronous delayed-update ESEKF with bounded correction work.

Prediction only takes a short lock.  The correction worker snapshots the history,
replays delayed measurements outside that lock, catches up optimistically, then
performs a small final handover.  This keeps high-rate state publication live.
"""
from __future__ import annotations
import bisect, math, threading, time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np
from sgmh_slam.esekf_core import N_ERR, EsekfConfig, _Node as Node, error_jacobians, propagate_nominal, wrap_angle

EPS=1e-9; H=np.zeros((3,N_ERR));H[0,0]=H[1,1]=H[2,2]=1.
def _freeze(*arrays):
    for a in arrays:a.setflags(write=False)
def step(cfg,x,P,dt,v,w):
    F,G=error_jacobians(x,dt,v,w);Q=np.diag([cfg.sigma_v**2,cfg.sigma_omega**2,cfg.sigma_lat**2,cfg.sigma_bias_walk**2*dt,cfg.sigma_scale_walk**2*dt]);Pn=F@P@F.T+G@Q@G.T;Pn=.5*(Pn+Pn.T);xn=propagate_nominal(x,dt,v,w);_freeze(xn,Pn);return xn,Pn
def innovation(x,P,z,R):
    y=np.array([z[0]-x[0],z[1]-x[1],float(wrap_angle(z[2]-x[2]))]);S=H@P@H.T+R;return y,S,float(y@np.linalg.solve(S,y))
def pose_update(x,P,z,R):
    y,S,_=innovation(x,P,z,R);K=P@H.T@np.linalg.inv(S);dx=K@y;I=np.eye(N_ERR)-K@H;Pn=I@P@I.T+K@R@K.T;Pn=.5*(Pn+Pn.T);xn=x.copy();xn[:2]+=dx[:2];xn[2]=wrap_angle(xn[2]+dx[2]);xn[3:]+=dx[3:];_freeze(xn,Pn);return xn,Pn,dx
@dataclass
class Measurement: t:float;z:np.ndarray;R:np.ndarray;meta:object=None;t_rx:float=field(default_factory=time.perf_counter)
@dataclass
class _Logged: t:float;z:np.ndarray;R:np.ndarray
@dataclass
class CorrectionResult:
    accepted:bool;reason:str;t_meas:float;d2:Optional[float]=None;innovation:Optional[list]=None;dx:Optional[list]=None;pose_post:Optional[list]=None;cov_post:Optional[list]=None;meta:object=None;late:bool=False;catchup_iters:int=0;handover_steps:int=0;forced_handover:bool=False;queue_s:float=0.;compute_s:float=0.;handover_lock_s:float=0.;e2e_s:float=0.
@dataclass(frozen=True)
class Snapshot: t:float;x:np.ndarray;P:np.ndarray;v:float;w:float;epoch:int;seq:int
def _replay(cfg,start,tail,updates):
    out=[start];u=0
    for node in tail:
        while u<len(updates) and updates[u].t<=node.t+EPS:
            m=updates[u];u+=1;prev=out[-1]
            if m.t-prev.t>EPS:
                tt=m.t if m.t<node.t-EPS else node.t;x,P=step(cfg,prev.x,prev.P,tt-prev.t,node.v,node.w);out.append(Node(tt,x,P,node.v,node.w));prev=out[-1]
            x,P,_=pose_update(prev.x,prev.P,m.z,m.R);out[-1]=Node(prev.t,x,P,prev.v,prev.w)
        prev=out[-1];dt=node.t-prev.t
        if dt>EPS:x,P=step(cfg,prev.x,prev.P,dt,node.v,node.w);out.append(Node(node.t,x,P,node.v,node.w))
    return out
def _pct(values):
    if not values:return {"n":0}
    a=np.asarray(values,float)*1e3;return {"n":int(a.size),"median_ms":float(np.median(a)),"p95_ms":float(np.percentile(a,95)),"p99_ms":float(np.percentile(a,99)),"max_ms":float(a.max())}
class AsyncEsekf:
    def __init__(self,config:Optional[EsekfConfig]=None,max_pending:int=8,handover_max_steps:int=4,handover_max_iters:int=25,future_tolerance:float=.05,prune_slack:float=.5,forced_policy:str="replay_under_lock"):
        # forced_policy: what to do when catch-up cannot converge. "replay_under_lock" (original) re-integrates the whole
        # backlog while predict() is blocked; "shift" applies the correction's state/covariance delta at the catch-up time to
        # the newer nodes (array adds only, first-order in the backlog length; audit S5 / Concern C).
        self.forced_policy=str(forced_policy)
        self.cfg=config or EsekfConfig();self.max_pending=int(max_pending);self.handover_max_steps=int(handover_max_steps);self.handover_max_iters=int(handover_max_iters);self.future_tolerance=float(future_tolerance);self.prune_slack=float(prune_slack)
        self._lock=threading.Lock();self._hist=[];self._times=[];self._log=[];self._epoch=0;self._seq=0;self._latest=None;self._consecutive_rejects=0
        self._cv=threading.Condition();self._q=deque();self._busy=False;self._stop=False;self._thread=None;self.on_result=None
        self.stats={k:0 for k in ("accepted","gated","soft","too_old","future","duplicate","uninitialized","stale_epoch","late_applied","dropped_overflow","forced_handover","bad_input","submitted")};self._lat={k:deque(maxlen=4096) for k in ("predict","predict_lock_wait","queue","compute","handover_lock","e2e")}
    @property
    def initialized(self):return self._latest is not None
    def latest(self):return self._latest
    def initialize(self,t,pose,P0=None):
        c=self.cfg;x=np.array([pose[0],pose[1],wrap_angle(pose[2]),0.,0.],float)
        if P0 is None:P0=np.diag([c.init_sigma_xy**2,c.init_sigma_xy**2,c.init_sigma_theta**2,c.init_sigma_bias**2,c.init_sigma_scale**2])
        P0=np.asarray(P0,float).copy();_freeze(x,P0)
        with self._lock:self._epoch+=1;self._hist=[Node(t,x,P0,0.,0.)];self._times=[t];self._log=[];self._consecutive_rejects=0;self._seq+=1;self._latest=Snapshot(t,x,P0,0.,0.,self._epoch,self._seq)
    def predict(self,t,v,w):
        if not(math.isfinite(t) and math.isfinite(v) and math.isfinite(w)):self.stats["bad_input"]+=1;return False
        t0=time.perf_counter()
        with self._lock:
            t1=time.perf_counter()
            if not self._hist:return False
            last=self._hist[-1];dt=t-last.t
            if dt<=0:return False
            x,P=step(self.cfg,last.x,last.P,dt,v,w);self._hist.append(Node(t,x,P,float(v),float(w)));self._times.append(t);self._prune_locked();self._seq+=1;self._latest=Snapshot(t,x,P,float(v),float(w),self._epoch,self._seq)
        self._lat["predict_lock_wait"].append(t1-t0);self._lat["predict"].append(time.perf_counter()-t0);return True
    def _prune_locked(self):
        horizon=self._times[-1]-self.cfg.history_seconds
        if self._times[0]>=horizon-self.prune_slack:return
        cut=min(bisect.bisect_left(self._times,horizon),len(self._hist)-2)
        if cut>0:del self._hist[:cut];del self._times[:cut]
        while self._log and self._log[0].t<self._times[0]:self._log.pop(0)
    def submit_measurement(self,t,z,R,meta=None):
        try:z=np.asarray(z,float).reshape(3);R=np.asarray(R,float).reshape(3,3)
        except(ValueError,TypeError):self.stats["bad_input"]+=1;return False
        if not(math.isfinite(t) and np.all(np.isfinite(z)) and np.all(np.isfinite(R))):self.stats["bad_input"]+=1;return False
        with self._cv:
            if len(self._q)>=self.max_pending:self._q.popleft();self.stats["dropped_overflow"]+=1
            self._q.append(Measurement(float(t),z,.5*(R+R.T),meta));self.stats["submitted"]+=1;self._cv.notify()
        return True
    def start(self):
        if self._thread and self._thread.is_alive():return
        self._stop=False;self._thread=threading.Thread(target=self._run,name="esekf-correction",daemon=True);self._thread.start()
    def stop(self,timeout=2.):
        with self._cv:self._stop=True;self._cv.notify_all()
        if self._thread:self._thread.join(timeout)
    def wait_idle(self,timeout=10.):
        with self._cv:return self._cv.wait_for(lambda:not self._q and not self._busy,timeout)
    def _run(self):
        while True:
            with self._cv:
                while not self._q and not self._stop:self._cv.wait(.1)
                if self._stop:return
                m=self._q.popleft();self._busy=True
            try:self.process(m)
            except Exception:self.stats["bad_input"]+=1
            finally:
                with self._cv:self._busy=False;self._cv.notify_all()
    def _finish(self,res,m,key=None):
        if key:self.stats[key]+=1
        res.e2e_s=time.perf_counter()-m.t_rx
        if res.accepted or key=="gated":
            for k,v in (("e2e",res.e2e_s),("queue",res.queue_s),("compute",res.compute_s)):self._lat[k].append(v)
        if self.on_result:
            try:self.on_result(res)
            except Exception:pass
        return res
    def process(self,m):
        t0=time.perf_counter();res=CorrectionResult(False,"",m.t,meta=m.meta,queue_s=t0-m.t_rx)
        with self._lock:
            if not self._hist:res.reason="uninitialized";return self._finish(res,m,"uninitialized")
            hist,times,log,epoch=list(self._hist),list(self._times),list(self._log),self._epoch
        if m.t<times[0]:res.reason="too_old";return self._finish(res,m,"too_old")
        if m.t>times[-1]+self.future_tolerance:res.reason="future";return self._finish(res,m,"future")
        tm=min(m.t,times[-1]);res.t_meas=tm
        if any(abs(e.t-tm)<1e-6 for e in log):res.reason="duplicate";return self._finish(res,m,"duplicate")
        ups=[e for e in log if e.t>tm+EPS];res.late=bool(ups);i=bisect.bisect_right(times,tm)-1;base=hist[i];split=tm>base.t+EPS and i+1<len(hist)
        if split:nxt=hist[i+1];xk,Pk=step(self.cfg,base.x,base.P,tm-base.t,nxt.v,nxt.w);vi,wi=nxt.v,nxt.w
        else:xk,Pk,vi,wi=base.x,base.P,base.v,base.w
        y,_,d2=innovation(xk,Pk,m.z,m.R);res.d2=d2;res.innovation=y.tolist();Reff=m.R;soft=False
        if d2>self.cfg.gate_chi2:
            self._consecutive_rejects+=1
            if self._consecutive_rejects<self.cfg.recover_after_rejects:res.reason="gated";res.compute_s=time.perf_counter()-t0;return self._finish(res,m,"gated")
            Reff=m.R*(d2/self.cfg.gate_chi2);soft=True
        self._consecutive_rejects=0;xpost,Ppost,dx=pose_update(xk,Pk,m.z,Reff);start=Node(tm,xpost,Ppost,vi,wi);keep=hist[:i+1] if split else hist[:i];full=keep+_replay(self.cfg,start,hist[i+1:],ups);full_times=[n.t for n in full];iters=0
        while True:
            with self._lock:
                lock0=time.perf_counter()
                if self._epoch!=epoch:res.reason="stale_epoch";res.compute_s=lock0-t0;return self._finish(res,m,"stale_epoch")
                j=bisect.bisect_right(self._times,full[-1].t+EPS);delta=self._hist[j:];forced=len(delta)>self.handover_max_steps
                if not forced or iters>=self.handover_max_iters:
                    if delta and forced and self.forced_policy=="shift" and j>0 and abs(self._hist[j-1].t-full[-1].t)<1e-6:
                        ref=self._hist[j-1];dx=full[-1].x-ref.x;dx[2]=wrap_angle(dx[2]);dP=full[-1].P-ref.P
                        for nd in delta:
                            xs=nd.x+dx;xs[2]=wrap_angle(xs[2]);Ps=nd.P+dP;Ps=.5*(Ps+Ps.T);_freeze(xs,Ps);full.append(Node(nd.t,xs,Ps,nd.v,nd.w))
                        full_times=[n.t for n in full];self.stats["shift_handover"]=self.stats.get("shift_handover",0)+1
                    elif delta:full.extend(_replay(self.cfg,full[-1],delta,[])[1:]);full_times=[n.t for n in full]
                    self._hist,self._times=full,full_times;k=bisect.bisect_right([e.t for e in self._log],tm);self._log.insert(k,_Logged(tm,m.z,Reff));self._epoch+=1;self._seq+=1;last=full[-1];self._latest=Snapshot(last.t,last.x,last.P,last.v,last.w,self._epoch,self._seq);lock1=time.perf_counter();break
            full.extend(_replay(self.cfg,full[-1],delta,[])[1:]);full_times=[n.t for n in full];iters+=1
        res.accepted=True;res.reason="soft_accepted" if soft else "accepted";res.dx=dx.tolist();res.pose_post=xpost[:3].tolist();res.cov_post=Ppost[:3,:3].tolist();res.catchup_iters=iters;res.handover_steps=len(delta);res.forced_handover=forced and iters>=self.handover_max_iters;res.handover_lock_s=lock1-lock0;res.compute_s=lock0-t0;self._lat["handover_lock"].append(res.handover_lock_s)
        if res.forced_handover:self.stats["forced_handover"]+=1
        if res.late:self.stats["late_applied"]+=1
        if soft:self.stats["soft"]+=1
        return self._finish(res,m,"accepted")
    def state_at(self,t):
        with self._lock:
            if not self._hist or t<self._times[0]:return None
            if t>=self._times[-1]:n=self._hist[-1];return n.x[:3].copy(),n.P[:3,:3].copy()
            j=bisect.bisect_right(self._times,t);a,b=self._hist[j-1],self._hist[j]
        q=(t-a.t)/max(b.t-a.t,1e-12);return np.array([(1-q)*a.x[0]+q*b.x[0],(1-q)*a.x[1]+q*b.x[1],wrap_angle(a.x[2]+q*wrap_angle(b.x[2]-a.x[2]))]),(1-q)*a.P[:3,:3]+q*b.P[:3,:3]
    def history(self):
        with self._lock:return list(self._hist)
    def latency_summary(self):return {k:_pct(list(v)) for k,v in self._lat.items()}
