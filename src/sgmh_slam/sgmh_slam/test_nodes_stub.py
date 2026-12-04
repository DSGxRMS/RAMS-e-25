import sys, math, shutil, numpy as np
sys.path.insert(0,"/home/claude/tests"); sys.path.insert(0,"/home/claude")
import ros_stubs as build; from ros_stubs import Msg
import sgmh_slam.slam_core as sc
from sgmh_slam.scan_matching import rot
import sgmh_slam.esekf_node as en, sgmh_slam.hypothesis_node as hn
sc.RUNTIME_DIR.mkdir(exist_ok=True)
E=en.EsekfNode(); S=hn.SlamNode(); S.params["wait_for_workers"]=False
a,b=40.0,25.0
th=np.linspace(0,2*np.pi,4000); cx,cy=a*np.cos(th),b*np.sin(th)
s=np.concatenate([[0],np.cumsum(np.hypot(np.diff(cx),np.diff(cy)))]); L=s[-1]
cen=lambda sd: np.array([np.interp(sd%L,s,cx),np.interp(sd%L,s,cy)])
def pose_at(t):
    p,q=cen(8*t),cen(8*t+0.5); return p[0],p[1],math.atan2(q[1]-p[1],q[0]-p[0])
cones=[]
for sd in np.arange(0,L,3.0):
    p,q=cen(sd),cen(sd+0.3); tv=(q-p)/np.linalg.norm(q-p); nv=np.array([-tv[1],tv[0]]); cones+=[p+1.7*nv,p-1.7*nv]
cones=np.array(cones); rng=np.random.default_rng(0)
def stamp(m,t): m.header.stamp.sec=int(t); m.header.stamp.nanosec=int(round((t%1)*1e9))
nmeas=0; nupd=0
for k in range(0,6001):
    t=k*0.01; x,y,yaw=pose_at(t)
    g=Msg(); stamp(g,t); g.pose.pose.position.x=x; g.pose.pose.position.y=y
    g.pose.pose.orientation.z=math.sin(yaw/2); g.pose.pose.orientation.w=math.cos(yaw/2)
    E._odom_cb(g)
    for m in E.pubs["/esekf/odom"][-1:]: S._esekf_cb(m)
    E.pubs["/esekf/odom"].clear()
    if k>0 and k%25==0:                                   # cones @ 4 Hz
        loc=(cones-[x,y])@rot(yaw); mk=(loc[:,0]>0.2)&(loc[:,0]<15)&(abs(loc[:,1])<8)
        loc=loc[mk]+rng.normal(0,0.05,(mk.sum(),2))
        c=Msg(); stamp(c,t); c.pts=[tuple(r) for r in loc]
        S._cones_cb(c)
        for m in S.pubs["/slam/pose_measurement"]: E._meas_cb(m); nmeas+=1
        S.pubs["/slam/pose_measurement"].clear()
        for m in E.pubs["/esekf/update_result"]: S._update_result_cb(m); nupd+=1
        E.pubs["/esekf/update_result"].clear()
print("measurements",nmeas,"posterior updates",nupd, S._counters, "map",S._map.size)
E._log_cb(); print(E.log[-1])
print([l for l in S.log if "[ICP]" in l][-1])
print("files:",sorted(p.name for p in sc.RUNTIME_DIR.iterdir()))
