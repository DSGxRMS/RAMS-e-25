import sys, types
class Msg:
    _num = {"sec","nanosec","x","y","z","w","data"}
    def __init__(self, **kw): self.__dict__.update(kw)
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        v = 0.0 if k in Msg._num else ([0.0]*36 if k=="covariance" else Msg())
        self.__dict__[k]=v; return v
def mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name]=m; return m
class Node:
    def __init__(self,name): self.subs={}; self.pubs={}; self.params={}; self.log=[]
    def declare_parameter(self,n,v): self.params[n]=v
    def get_parameter(self,n): return types.SimpleNamespace(value=self.params[n])
    def create_subscription(self,t,topic,cb,q): self.subs[topic]=cb
    def create_publisher(self,t,topic,q):
        out=[]; self.pubs[topic]=out; return types.SimpleNamespace(publish=out.append)
    def create_timer(self,*a): pass
    def get_logger(self):
        l=types.SimpleNamespace(); 
        for n in("info","warn","debug","error"): setattr(l,n,lambda m,_s=self: _s.log.append(m))
        return l
mod("rclpy"); mod("rclpy.node",Node=Node)
mod("rclpy.qos",QoSProfile=lambda **k:None,HistoryPolicy=types.SimpleNamespace(KEEP_LAST=1),ReliabilityPolicy=types.SimpleNamespace(BEST_EFFORT=1))
for m,names in {"geometry_msgs.msg":["PoseStamped","PoseWithCovarianceStamped"],"nav_msgs.msg":["Odometry"],"sensor_msgs.msg":["PointCloud2"],"std_msgs.msg":["Int32","Header"]}.items():
    mod(m.split(".")[0]); mod(m,**{n:Msg for n in names})
mod("sensor_msgs_py"); 
mod("sensor_msgs_py.point_cloud2",read_points=lambda msg,field_names=None,skip_nans=True: msg.pts, create_cloud_xyz32=lambda h,p: Msg(pts=p))
sys.modules["sensor_msgs_py"].point_cloud2=sys.modules["sensor_msgs_py.point_cloud2"]
