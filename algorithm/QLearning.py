import numpy as np
import pandas as pd

class QLearning:
    def __init__(self, n_states, n_actions, epsilon=0.001, alpha=0.5, gamma=0.9, q_init=0):
        # Original tuning note: alpha=0.5, gamma=0.5.
        self.n_states = n_states
        self.n_actions = n_actions
        self.qtable = np.ones((n_states, n_actions)) * q_init
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.q_init = q_init
        self.step = 0

    def choose_action(self, state, epsi=None):
        if epsi is None:
            epsilon = self.epsilon
        else:
            epsilon = epsi
        # Optional exploration schedule:
        # if self.step > 300:
        #     epsilon = -1
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)
        max_actions = np.where(self.qtable[state] == self.qtable[state].max())[0]
        action = np.random.choice(max_actions)
        self.step += 1
        return action

    def learn(self, state, state_next, action, reward):
        q_next = self.qtable[state_next].max()
        q_target = reward + self.gamma * q_next
        q_eval = self.qtable[state, action]
        self.qtable[state, action] = q_eval * (1 - self.alpha) + q_target * self.alpha

    # Extra Q-table update.
    def learn_extra(self, state, state_next, action_real, action_sim, reward, beta=1):
        q_next = self.qtable[state_next].max()
        q_target = reward + self.gamma * q_next
        q_eval = self.qtable[state, action_real]
        q_eval_sim = self.qtable[state, action_sim]
        target_coe = (max(abs(q_eval_sim), 1) / max(abs(q_eval), 1)) ** beta
        self.qtable[state, action_sim] = q_eval_sim * (1 - self.alpha) + self.alpha * q_target * target_coe

    def reset(self):
        self.qtable = np.ones((self.n_states, self.n_actions)) * self.q_init
        self.step = 0

    def get_state_q(self, state):
        return self.qtable[state]

    def save_q(self, path):
        import scipy.io as sio
        sio.savemat(path, {"Q": self.qtable})

    def load_q(self, path):
        import scipy.io as sio
        self.qtable = sio.loadmat(path)['Q']
