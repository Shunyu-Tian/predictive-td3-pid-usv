import numpy as np
import torch


class ReplayBuffer:
    def __init__(self,state_dim,action_dim,max_size=100000,seed=0,device='cpu'):
        self.capacity=int(max_size)
        if self.capacity<1: raise ValueError('max_size must be positive')
        self.state=np.zeros((self.capacity,state_dim),dtype=np.float32)
        self.next_state=np.zeros_like(self.state)
        self.action=np.zeros((self.capacity,action_dim),dtype=np.float32)
        self.reward=np.zeros((self.capacity,1),dtype=np.float32)
        self.not_done=np.zeros_like(self.reward)
        self.ptr=self.size=0;self.device=device
        self.rng=np.random.default_rng(seed)

    def add(self,state,action,next_state,reward,done):
        i=self.ptr
        self.state[i],self.action[i],self.next_state[i]=state,action,next_state
        self.reward[i],self.not_done[i]=reward,1-float(done)
        self.ptr=(i+1)%self.capacity;self.size=min(self.size+1,self.capacity)

    def sample(self,batch_size):
        if not self.size: raise ValueError('Cannot sample an empty replay buffer')
        i=self.rng.integers(self.size,size=batch_size)
        return tuple(torch.as_tensor(x[i],device=self.device) for x in
                     (self.state,self.action,self.next_state,self.reward,self.not_done))
