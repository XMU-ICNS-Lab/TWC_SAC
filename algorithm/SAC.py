import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = []
        self.capacity = capacity
        self.position = 0

    def add(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'next_states': np.array(next_states),
            'dones': np.array(dones)
        }

    def __len__(self):
        return len(self.buffer)


class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.state_norm = nn.LayerNorm(state_dim)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in [self.fc1, self.fc2]:
            nn.init.xavier_normal_(layer.weight)
            nn.init.constant_(layer.bias, 0)
        nn.init.uniform_(self.fc3.weight, -0.01, 0.01)
        nn.init.constant_(self.fc3.bias, 0)

    def forward(self, x):
        x = self.state_norm(x)
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return F.softmax(self.fc3(x), dim=1)


class QValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNet, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_normal_(layer.weight)
            nn.init.constant_(layer.bias, 0)
    def forward(self, x):
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return self.fc3(x)


class SAC:
    def __init__(self, state_dim, action_dim, hidden_dim=128,
                 actor_lr=0.1, critic_lr=0.1, alpha_lr=1e-4,  # LR candidates: 0.1, 0.001, 0.0001; alternative: 3e-4.
                 tau=0.005, gamma=0.95,  # Best observed gamma; candidates: 0.9, 0.7, 0.5, 0.3.
                 device="cuda" if torch.cuda.is_available() else "cpu",
                 buffer_capacity=1e5):

        # Preserve the original parameter structure.
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.alpha_lr = alpha_lr
        self.tau = tau
        self.gamma = gamma
        self.device = device

        # Initialize the networks while preserving the original names.
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_critic_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_critic_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)

        # Initialize the target networks using the original logic.
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        # Initialize optimizers while preserving the original names.
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=critic_lr)

        # Entropy temperature with automatic adjustment.
        self.target_entropy = -0.98 * np.log(1 / action_dim)  # Adjusted target entropy.
        self.log_alpha = torch.tensor(np.log(0.1), dtype=torch.float, device=device)
        self.log_alpha.requires_grad = True
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        # Experience replay buffer.
        self.buffer = ReplayBuffer(int(buffer_capacity))

        # Exploration parameters retained for compatibility.
        self.epsilon = 0.9  # Initial exploration rate.
        self.min_epsilon = 0.1
        self.epsilon_decay = (self.epsilon - self.min_epsilon) / 300  # Alternative schedule: 0.995.

        self.total_steps = 0

    def reset_parameters(self):
        """Reset all learnable parameters and optimizer state."""
        # Reset network parameters.
        self.actor.reset_parameters()
        self.critic_1.reset_parameters()
        self.critic_2.reset_parameters()
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        # Reset optimizers.
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=self.critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=self.critic_lr)

        # Reset the entropy parameter.
        self.log_alpha = torch.tensor(np.log(0.1), dtype=torch.float, device=self.device)
        self.log_alpha.requires_grad = True
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr)

        # Reset exploration parameters.
        self.epsilon = 0.9
        self.total_steps = 0

    def choose_action(self, state):
        """Select an action using the enhanced exploration mechanism."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        state = torch.tensor([state], dtype=torch.float).to(self.device)
        with torch.no_grad():
            probs = self.actor(state)
        return Categorical(probs).sample().item()

    def calc_target(self, rewards, next_states, dones):
        """Compute the improved target value."""
        next_probs = self.actor(next_states)
        next_log_probs = torch.log(next_probs + 1e-8)
        entropy = -torch.sum(next_probs * next_log_probs, dim=1, keepdim=True)

        q1 = self.target_critic_1(next_states)
        q2 = self.target_critic_2(next_states)
        min_q = torch.min(q1, q2)  # Use the minimum of the two critics.

        next_value = torch.sum(next_probs * min_q, dim=1, keepdim=True)
        next_value += self.log_alpha.exp() * entropy

        return rewards + self.gamma * next_value * (1 - dones)

    def soft_update(self, net, target_net):
        """Apply the original soft-update logic."""
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def update(self, transition_dict):
        """Update the networks with the enhanced training procedure."""
        # Convert the transition data while preserving the original structure.
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions'], dtype=torch.long).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # Validate and normalize the action dimensions.
        if actions.dim() == 1:
            actions = actions.unsqueeze(1)
        elif actions.dim() == 2 and actions.size(1) != 1:
            raise ValueError(f"Invalid action dimensions: {actions.shape}")

        # Update the double-Q critics.
        td_target = self.calc_target(rewards, next_states, dones)

        current_q1 = self.critic_1(states).gather(1, actions)
        current_q2 = self.critic_2(states).gather(1, actions)

        critic1_loss = F.mse_loss(current_q1, td_target.detach())
        critic2_loss = F.mse_loss(current_q2, td_target.detach())

        self.critic_1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic_1_optimizer.step()

        self.critic_2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic_2_optimizer.step()

        # Update the actor with entropy regularization.
        probs = self.actor(states)
        log_probs = torch.log(probs + 1e-8)
        entropy = -torch.sum(probs * log_probs, dim=1, keepdim=True)

        with torch.no_grad():
            q1 = self.critic_1(states)
            q2 = self.critic_2(states)
            min_q = torch.min(q1, q2)

        policy_loss = torch.mean(torch.sum(probs * (self.log_alpha.exp() * log_probs - min_q), dim=1))

        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()

        # Update the entropy temperature.
        alpha_loss = (entropy.detach() - self.target_entropy).mean() * self.log_alpha.exp()

        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        # Update the target networks.
        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)

        # Decay the exploration rate.
        self.epsilon = max(self.min_epsilon, self.epsilon - self.epsilon_decay)
        self.total_steps += 1
