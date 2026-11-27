"""Collect predictor data, train TD3-PID or run a policy in VRX Classic."""
import argparse
from pathlib import Path
import numpy as np
import torch
from TD3_network import TD3,device
from replay_buffer import ReplayBuffer
from transformer import USVTransformer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['collect','train','evaluate'],default='train')
    p.add_argument('--predictor');p.add_argument('--actor')
    p.add_argument('--episodes',type=int,default=1000);p.add_argument('--steps',type=int,default=200)
    p.add_argument('--warmup',type=int,default=5000);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=512);p.add_argument('--output',default='checkpoints/td3')
    p.add_argument('--model',default='wamv');p.add_argument('--left-topic',default='/wamv/thrusters/left_thrust_cmd')
    p.add_argument('--right-topic',default='/wamv/thrusters/right_thrust_cmd')
    p.add_argument('--model-topic',default='/gazebo/model_states')
    a=p.parse_args();torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    if a.episodes<1 or a.steps<1:p.error('episodes and steps must be positive')
    predictor=None
    if a.mode!='collect':
        if not a.predictor:p.error('Supply --predictor or use --mode collect first')
        predictor=USVTransformer();predictor.load_state_dict(torch.load(a.predictor,map_location='cpu',weights_only=True));predictor.eval()
    policy=TD3(130,6,.005,tau=.005,policy_noise=.001,noise_clip=.003)
    if a.actor:policy.load_actor(a.actor)
    if a.mode=='evaluate' and not a.actor:p.error('Evaluation requires --actor directory')
    from vrx_env import VRXEnv
    env=VRXEnv(predictor,model=a.model,left_topic=a.left_topic,right_topic=a.right_topic,model_topic=a.model_topic,steps=a.steps)
    replay=ReplayBuffer(130,6,device=device,seed=a.seed)
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    total=0;states=[];controls=[];episodes=[]
    try:
        for ep in range(a.episodes):
            state=env.reset()
            for step in range(a.steps):
                random_action=rng.uniform(-.005,.005,6)
                if a.mode=='collect' or (a.mode=='train' and total<a.warmup):action=random_action
                else:
                    action=policy.select_action(state)
                    if a.mode=='train':action=np.clip(action+rng.normal(0,.001,6),-.005,.005)
                next_state,reward,terminated,truncated=env.step(action)
                if a.mode=='collect':
                    states.append(env.last_feature.copy());controls.append(env.last_control.copy());episodes.append(ep)
                if a.mode=='train':
                    replay.add(state,action,next_state,reward,terminated)
                    if total>=a.warmup and replay.size>=a.batch_size:policy.train(replay,a.batch_size)
                state=next_state;total+=1
                if terminated or truncated:break
            if a.mode=='train':policy.save(str(output))
        if a.mode=='collect':
            # Separate files keep sequence windows from crossing episode resets.
            epids=np.asarray(episodes)
            for ep in range(a.episodes):
                mask=epids==ep
                np.savez_compressed(output/f'episode_{ep:04d}.npz',states=np.asarray(states)[mask],controls=np.asarray(controls)[mask])
    finally:env.close()

if __name__=='__main__':main()
