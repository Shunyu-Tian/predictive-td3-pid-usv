#! /usr/bin/env python
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# Device
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================================
# Actor Network
# =========================================================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, 500)
        self.l2 = nn.Linear(500, 500)
        self.l3 = nn.Linear(500, 500)
        self.l4 = nn.Linear(500, action_dim)

        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        a = F.relu(self.l3(a))
        return self.max_action * torch.tanh(self.l4(a))

# =========================================================
# Critic Network (Twin Q)
# =========================================================
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        self.l1 = nn.Linear(state_dim + action_dim, 500)
        self.l2 = nn.Linear(500, 500)
        self.l3 = nn.Linear(500, 500)
        self.l4 = nn.Linear(500, 1)

        self.l5 = nn.Linear(state_dim + action_dim, 500)
        self.l6 = nn.Linear(500, 500)
        self.l7 = nn.Linear(500, 500)
        self.l8 = nn.Linear(500, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)

        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = F.relu(self.l3(q1))
        q1 = self.l4(q1)

        q2 = F.relu(self.l5(sa))
        q2 = F.relu(self.l6(q2))
        q2 = F.relu(self.l7(q2))
        q2 = self.l8(q2)
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = F.relu(self.l3(q1))
        q1 = self.l4(q1)
        return q1

# =========================================================
# TD3 with CPU-safe model loading
# =========================================================
class TD3(object):
    def __init__(self, state_dim, action_dim, max_action, discount=0.99, tau=0.005, policy_noise=0.1, noise_clip=0.3, policy_freq=2):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4, weight_decay=1e-5)

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4, weight_decay=1e-5)

        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.total_it = 0

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            action = self.actor(state).cpu().numpy().flatten()
        return action

    def train(self, replay_buffer, batch_size=512):
        self.total_it += 1

        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * self.discount * target_Q

        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, save_dir):
        from pathlib import Path
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        torch.save(self.critic.state_dict(), f"{save_dir}/critic")
        torch.save(self.critic_optimizer.state_dict(), f"{save_dir}/critic_optimizer")
        torch.save(self.actor.state_dict(), f"{save_dir}/actor")
        torch.save(self.actor_optimizer.state_dict(), f"{save_dir}/actor_optimizer")

    def load_actor(self, model_path):
        """Load the supplied architecture's actor for inference, without critic files."""
        from pathlib import Path
        path = Path(model_path) / "actor"
        self.actor.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        self.actor.eval()
        self.actor_target = copy.deepcopy(self.actor)

    def load(self, model_path):
        # CPU-safe loading
        self.critic.load_state_dict(torch.load(f"{model_path}/critic", map_location=device, weights_only=True))
        self.critic_optimizer.load_state_dict(torch.load(f"{model_path}/critic_optimizer", map_location=device, weights_only=True))
        self.critic_target = copy.deepcopy(self.critic)

        self.actor.load_state_dict(torch.load(f"{model_path}/actor", map_location=device, weights_only=True))
        self.actor_optimizer.load_state_dict(torch.load(f"{model_path}/actor_optimizer", map_location=device, weights_only=True))
        self.actor_target = copy.deepcopy(self.actor)
