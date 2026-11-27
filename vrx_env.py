"""ROS1 / Gazebo Classic VRX adapter, separate from ROS2 PX4 hardware I/O."""
import math
import time
from collections import deque
import numpy as np
import torch


def wrap(x): return math.atan2(math.sin(x),math.cos(x))


class VRXEnv:
    def __init__(self,predictor=None,dt=0.1,radius=15,speed=1.2,model='wamv',
                 model_topic='/gazebo/model_states',left_topic='/wamv/thrusters/left_thrust_cmd',
                 right_topic='/wamv/thrusters/right_thrust_cmd',steps=200):
        import rospy
        from gazebo_msgs.msg import ModelStates
        from std_msgs.msg import Float32
        self.ros=rospy;self.Float32=Float32;self.model=model
        self.dt,self.radius,self.speed,self.steps=dt,radius,speed,steps
        if dt<=0 or radius<=0 or speed<=0: raise ValueError('Positive dt, radius and speed required')
        if not rospy.core.is_initialized():rospy.init_node('predictive_td3_pid')
        self.left=rospy.Publisher(left_topic,Float32,queue_size=1)
        self.right=rospy.Publisher(right_topic,Float32,queue_size=1)
        self.msg=None;self.received=0
        self.sub=rospy.Subscriber(model_topic,ModelStates,self.callback,queue_size=1)
        self.predictor=predictor
        if predictor is not None:predictor.eval()
        deadline=time.monotonic()+15
        while self.msg is None and time.monotonic()<deadline and not rospy.is_shutdown():time.sleep(0.02)
        if self.msg is None:raise TimeoutError('No Gazebo vessel states; check model name/topic')
        self.low=np.array([1.740,1.835,.005,1.800,3.019,.108])
        self.high=np.array([2.583,3.196,.025,5.000,6.619,.500])
        self.reset()

    def callback(self,msg):
        if self.model in msg.name:
            i=msg.name.index(self.model);self.msg=(msg.pose[i],msg.twist[i]);self.received=time.monotonic()

    def measure(self):
        if time.monotonic()-self.received>2:raise TimeoutError('Gazebo state stream is stale')
        pose,vel=self.msg;q=pose.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        c,s=math.cos(yaw),math.sin(yaw)
        u=c*vel.linear.x+s*vel.linear.y;v=-s*vel.linear.x+c*vel.linear.y
        return np.array([pose.position.x,pose.position.y,yaw,u,v,vel.angular.z])

    def reset(self):
        self.stop();self.k=(self.low+self.high)/2
        self.integral=np.zeros(2);self.previous_error=np.zeros(2)
        self.previous_velocity=np.zeros(2);self.last_action=np.zeros(6)
        self.last_control=np.zeros(2);self.state_history=deque(maxlen=20);self.control_history=deque(maxlen=20)
        self.t=0;self.hold=0;self.violations=0
        # Software episode reset: reference is recentered; Gazebo is not teleported.
        p=self.measure();self.center=p[:2]+np.array([self.radius,0])
        self.start_yaw=p[2];self.last_feature=np.array([p[3],p[4],p[2],0,0,p[5]])
        return self.observation(np.zeros(2))

    def reference_error(self,p):
        theta=math.pi+self.speed*self.t/self.radius
        pos=self.center+self.radius*np.array([math.cos(theta),math.sin(theta)])
        tangent=self.speed*np.array([-math.sin(theta),math.cos(theta)])
        vector=tangent+0.3*(pos-p[:2])
        desired_u=min(2.0,float(np.linalg.norm(vector)))
        desired_yaw=math.atan2(vector[1],vector[0])
        return np.array([desired_u-p[3],wrap(desired_yaw-p[2])])

    def observation(self,error):
        hs=np.zeros((20,6),dtype=np.float32);hu=np.zeros((20,2),dtype=np.float32)
        if self.state_history:
            hs[-len(self.state_history):]=np.array(self.state_history)
            hu[-len(self.control_history):]=np.array(self.control_history)
        if self.predictor is None:future=np.zeros(120,dtype=np.float32)
        else:
            with torch.no_grad():future=self.predictor.predict(torch.from_numpy(hs[None]),torch.from_numpy(hu[None])).numpy().reshape(-1)
        return np.concatenate((error,future,self.last_action,self.last_control)).astype(np.float32)

    def step(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(6,) or not np.isfinite(action).all():raise ValueError('Six finite gain increments required')
        self.k=np.clip(self.k+np.clip(action,-.005,.005),self.low,self.high)
        p=self.measure();err=self.reference_error(p)
        self.integral=np.clip(self.integral+err*self.dt,-1,1)
        de=(err-self.previous_error)/self.dt;de[1]=wrap(err[1]-self.previous_error[1])/self.dt
        gain=self.k.reshape(2,3)
        output=gain[:,0]*err+gain[:,1]*self.integral+gain[:,2]*de
        raw=np.array([output[0]-output[1],output[0]+output[1]])
        violated=bool((np.abs(raw)>1).any());self.violations=self.violations+1 if violated else 0
        thrust=np.clip(raw,-1,1)
        self.left.publish(self.Float32(data=float(thrust[0])))
        self.right.publish(self.Float32(data=float(thrust[1])))
        self.ros.sleep(self.dt);self.t+=self.dt
        now=self.measure();acc=(now[3:5]-p[3:5])/self.dt
        self.last_feature=np.array([now[3],now[4],now[2],acc[0],acc[1],now[5]],dtype=np.float32)
        # Control at the state sample, held until the following sample.
        self.last_control=np.array([(thrust[0]+thrust[1])/2,thrust[1]-thrust[0]],dtype=np.float32)
        self.state_history.append(self.last_feature);self.control_history.append(self.last_control.copy())
        self.last_action=np.clip(action,-.005,.005);self.previous_error=err
        current_err=self.reference_error(now)
        self.hold=self.hold+1 if abs(current_err[0])<.03 and abs(current_err[1])<.05 else 0
        terminated=self.violations>=50
        truncated=self.t>=self.steps*self.dt
        reward=-.5*float(current_err@current_err)-float(violated)+(10 if self.hold==20 else 0)-(20 if terminated else 0)
        return self.observation(current_err),reward,terminated,truncated

    def stop(self):
        self.left.publish(self.Float32(data=0));self.right.publish(self.Float32(data=0))

    def close(self):self.stop();self.sub.unregister()
