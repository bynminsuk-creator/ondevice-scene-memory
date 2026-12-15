"""Finite velocity-command test on the full classroom mesh using the old robot."""
import json
import math
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from gazebo_msgs.msg import ModelStates,ContactsState

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'dense_scene_mesh'


def main():
    rclpy.init();node=rclpy.create_node('rgb_classroom_mesh_robot_check')
    state={};counts=dict(odom=0,scan=0,states=0);trajectory=[];contacts=[];scan_info={}
    def odom(message):counts['odom']+=1
    def scan(message):
        counts['scan']+=1;finite=[v for v in message.ranges if math.isfinite(v) and message.range_min<=v<=message.range_max]
        scan_info.update(rays=len(message.ranges),valid_returns=len(finite),minimum=min(finite) if finite else None)
    def states(message):
        counts['states']+=1
        if 'mapping_robot' not in message.name:return
        pose=message.pose[message.name.index('mapping_robot')];q=pose.orientation
        state.update(x=pose.position.x,y=pose.position.y,z=pose.position.z,
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
        trajectory.append(dict(time=time.monotonic(),**state))
    def contact(message):
        for item in message.states:
            if 'iphone_classroom' in item.collision1_name or 'iphone_classroom' in item.collision2_name:
                contacts.append([item.collision1_name,item.collision2_name])
    subscriptions=[node.create_subscription(Odometry,'/odom',odom,50),node.create_subscription(LaserScan,'/scan',scan,50),
        node.create_subscription(ModelStates,'/model_states',states,50),node.create_subscription(ContactsState,'/contacts',contact,100)]
    publisher=node.create_publisher(Twist,'/cmd_vel',10)
    def spin(duration,v=0.,w=0.):
        end=time.monotonic()+duration
        while time.monotonic()<end:
            command=Twist();command.linear.x=v;command.angular.z=w;publisher.publish(command);rclpy.spin_once(node,timeout_sec=.03)
    result={}
    try:
        deadline=time.monotonic()+35
        while time.monotonic()<deadline and not (state and counts['odom']>5 and counts['scan']>2):rclpy.spin_once(node,timeout_sec=.1)
        if not state or not counts['scan']:raise RuntimeError(f'Robot startup timed out: {counts}')
        spin(1.);before=state.copy();spin(3.,.15);spin(1.);after=state.copy()
        distance=math.hypot(after['x']-before['x'],after['y']-before['y'])
        result['forward']=dict(start=before,end=after,distance_estimated_units=distance,passed=.25<distance<.7)
        before=state.copy();spin(3.,0.,.35);spin(1.);after=state.copy()
        angle=abs(math.atan2(math.sin(after['yaw']-before['yaw']),math.cos(after['yaw']-before['yaw'])))
        result['rotation']=dict(angle_rad=angle,passed=.5<angle<1.5)
        result['topics']=dict(counts=counts,latest_scan=scan_info,passed=counts['odom']>30 and counts['scan']>10 and scan_info.get('valid_returns',0)>0)
        result['mesh_contacts_during_clear_segment']=len(contacts)
        result['physical_scale_measured']=False;result['Nav2_tested']=False
        result['passed']=all(result[k]['passed'] for k in ['forward','rotation','topics']) and not contacts
        (OUT/'robot_trajectory.json').write_text(json.dumps(trajectory))
        (OUT/'robot_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
        if not result['passed']:raise RuntimeError('Robot motion or clear-segment contact check failed')
    finally:
        publisher.publish(Twist());rclpy.spin_once(node,timeout_sec=.05);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
