from parameter_setting import parameter_setting as ps
from algorithm import QLearning as QL
from parameter_quantization import parameter_quantization as PQ




def fix_jam():
    return ps.jamChannelSet[0], ps.jamPowerSet[0]




class Jammer:
    def __init__(self, n_states, n_actions):
        self.n_states = n_states
        self.n_actions = n_actions
        self.channel_list = ps.jamChannelSet
        self.jam_power_set = ps.jamPowerSet
        self.jam_agent = QL.QLearning(self.n_states, self.n_actions)
        self.state_idx = 0
        self.jam_power = ps.jamPowerSet[0]
        self.jam_act_idx = 0
        self.jam_channel = ps.jamChannelSet[0]
        self.jam_reward = 0

    def choose_action(self, state, step):

        self.state_idx = PQ.quantize_state_Jam(state)

        if step < -1:
            self.jam_act_idx = 18
        else:
            self.jam_act_idx = self.jam_agent.choose_action(self.state_idx)
        jam_power_idx = self.jam_act_idx // len(ps.jamChannelSet)
        jam_channel_idx = self.jam_act_idx % len(ps.jamChannelSet)
        self.jam_power = self.jam_power_set[jam_power_idx]
        self.jam_channel = self.channel_list[jam_channel_idx]
        # print("jam_channel:", self.jam_channel)

        return self.jam_channel, self.jam_power

    def learn(self, state, tx_channel):
        # print("jam_state:", state)
        self.state_idx_next = PQ.quantize_state_Jam(state)
        # # self.state_idx_next = tx_channel - 1
        # if fre == 0:
        #     fre_flag = 0
        # else:
        #     fre_flag = 1
        if tx_channel == self.jam_channel:
            channel_flag = 1
        else:
            channel_flag = 0
        self.jam_reward = channel_flag * 1000
        # self.jam_reward = channel_flag * 100 - Cj * self.jam_power + fre_flag * 50
        self.jam_agent.learn(self.state_idx, self.state_idx_next, self.jam_act_idx, self.jam_reward)

    def reset(self):
        self.jam_agent.reset()
        self.state_idx = 0
