###########################
## TODO: Set the experiment parameters here. The values below are test examples.
###############################


import numpy as np
from Function import function as f
### Output arrays and experiment dimensions.
EPISODE = 100##10
TIME_STEP = 2000###3000
data_size = [EPISODE, TIME_STEP]
save_array = {}
performance_num = 4
save_array['latency'] = np.zeros(data_size)
save_array['energy_consumption'] = np.zeros(data_size)
save_array['perceptual_precision'] = np.zeros(data_size)
save_array['utility'] = np.zeros(data_size)

#### Jammer actions and states.
jamPowerSet = [100, 80, 60, 40, 20]  # DQN: 60; SAC: 100.
jamChannelSet = [1,2,3,4,5,6,7,8,9,10,11]

jam_state_num = len(jamPowerSet) * len(jamChannelSet)
jam_action_num = len(jamPowerSet) * len(jamChannelSet)

jam_state_init = [jamChannelSet[0],jamPowerSet[0]]

#### SAC actions and states.
done = 0
channelSet_SAC = [1,2,3,4,5,6,7,8,9,10,11]
powerSet_SAC = [20,40,60,80,100]  # Unit: mW.
ComSet_SAC =[0,1,2,3,4,5,6,7,8]

state_num_SAC = 5  # Data size, channel gain, previous energy, latency, and perceptual accuracy.
action_num_SAC = len(channelSet_SAC) * len(powerSet_SAC)*len(ComSet_SAC)
# data = 1600000  # 200 kb in bits.
max_data = 1600000
min_data = 1590000
state_init_SAC = [max_data, 2, 60.44, 3.21, 0.7078]  # TODO: Replace with the official initial state.




###### TODO: The following values are test values. Replace them with large-model data and paper settings.

device_num = 8  # Number of devices.
batch_size = 32  # SAC training batch size.
noise = 1e-09

Tx_Coo = [8, 20]  # Stage-1 edge-server coordinates.
Tx_Coo_stage2 = [5, 10]  # Stage-2 edge-server coordinates.
Jam_Coo = [20, 2]  # Jammer coordinates.
End_Coo = [[40, 20], [40, 20], [40, 20], [40, 20], [40, 20], [40, 20], [40, 20], [40, 20]]  # Device coordinates.



perceptual_acc_list = [0.7078,0.7598,0.8134,0.843,0.8433,0.876,0.9058,0.9182,0.948]

perceptual_latency_list = [0.254,0.254,0.254,0.254,0.254,0.254,0.254,0.365,0.365]

packet_once_number = 1834 * 8  # Packet size per transmission, in bits.
bandwidth = 20e6
