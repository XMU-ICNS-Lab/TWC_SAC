import numpy as np
from math import *
from parameter_setting import parameter_setting as ps
from parameter_setting.parameter_setting import device_num
from parameter_setting.parameter_setting import performance_num
from parameter_setting.parameter_setting import max_data
from parameter_setting.parameter_setting import min_data

def cal_data(x):
    data = int(ps.min_data + (ps.max_data - ps.min_data) * log(x + 1) / log(8 + 1))
    return data


def get_the_action_map(powerSet, channelSet, modelSet):
    ActL = np.zeros((len(powerSet) * len(channelSet) * len(modelSet), 3))
    ai = 0
    for i in range(0, len(powerSet)):
        for j in range(0, len(channelSet)):
            for k in range(0, len(modelSet)):
                    ActL[ai, :] = [powerSet[i], channelSet[j], modelSet[k]]  # Store one action in row ai.
                    ai = ai + 1
    return ActL

def cal_h(distance,device_num,alpha = 2.5):
    h = [0.0] * device_num
    for i in range(device_num):
       h[i] = 46.8 + 10 * alpha *log10(distance[i])
       h[i] = 10 ** (- h[i] / 10)
    return h

def cal_jam_h(Jam_Coo,Tx_Coo,alpha = 2.5):
    J2Tx_dis = sqrt((Jam_Coo[0] - Tx_Coo[0])**2 + (Jam_Coo[1] - Tx_Coo[1])**2)
    h = 46.8 + 10 * alpha * log10(J2Tx_dis)
    h = 10 ** (- h / 10)
    return h

def get_init_params():
    agent_list = [0] * device_num
    action_list = [0] * device_num
    env_list = [0] * device_num
    state_list = [0] * device_num
    agent_action_idx = [0]*device_num
    next_state_list = [0] * device_num

    powerSet_list = [0] * device_num
    channelSet_list = [0] * device_num
    modelSet_list = [0] * device_num

    data_list = [0] * device_num
    h_list = [0] * device_num
    latency_list = [0] * device_num
    energy_consumption_list = [0] * device_num
    perceptual_precision_list = [0] * device_num

    reward_list = [0] * device_num
    reward_plot_list = [0] * device_num
    perfomance_List = [0] * device_num

    init_params = [agent_list, action_list, env_list,state_list,agent_action_idx,next_state_list]
    action_init_params = [powerSet_list,channelSet_list,modelSet_list]
    state_init_params = [data_list,h_list,latency_list,energy_consumption_list,perceptual_precision_list]
    utility_init_params = [reward_list,reward_plot_list,perfomance_List]
    return init_params,action_init_params,state_init_params,utility_init_params

def cal_mean_performance(performance_list):
    ave_latency = np.mean([performance_list[i]['latency'] for i in range(device_num)])
    ave_energy_consumption = np.mean([performance_list[i]['energy_consumption'] for i in range(device_num)])
    ave_perceptual_precision = np.mean([performance_list[i]['perceptual_precision'] for i in range(device_num)])
    ave_utility = np.mean([performance_list[i]['utility'] for i in range(device_num)])
    return ave_latency, ave_energy_consumption, ave_perceptual_precision, ave_utility

def cal_distance(End_Coo,Tx_Coo,device_num):
    dis = [0.0] * device_num
    for i in range(device_num):
        dis[i] = sqrt((End_Coo[i][0] - Tx_Coo[0])**2 + (End_Coo[i][1] - Tx_Coo[1])**2)

    return dis

def cal_interference_jam(Jam2Rx_gain, channel, jam_channel, jam_power):
    if channel == jam_channel:
        interference_jam = Jam2Rx_gain * jam_power
    else:
        interference_jam = 0
    return interference_jam

def cal_Sinr(power, h, interference_jam):
    return (power * h)/(interference_jam + ps.noise)

def cal_latency(data,sinr,Com_choose,perceptual_latency_list,packet_once_number):
    perceptual_latency = perceptual_latency_list[Com_choose]
    data_rate = ps.bandwidth * log2(1 + sinr)
    # print("sinr", sinr)

    length = ceil_div(data,packet_once_number)
    latency_sum = (0.000036 + (packet_once_number / data_rate)) * (length - 1)  # Seconds.
    trans_latency = 0.000036 + latency_sum + (data - (packet_once_number * (length-1))) / data_rate
    # print("trans_latency", trans_latency)
    latency = trans_latency + perceptual_latency
    return latency, trans_latency  # Seconds.


def ceil_div(a, b):
    return (a + b - 1) // b

def cal_energy_consumption(power,trans_latency):
    return (power / 1000) * trans_latency * 1000  # mJ.

def cal_perceptual_precision(model_choose,perceptual_acc_list):
    return perceptual_acc_list[model_choose]

def cal_utility(perceptual_precision,energy_consumption,latency,sinr):
    return perceptual_precision - 2 * energy_consumption - 1.5 * latency + 9.5 * (1 if sinr > 0.22 else 0)

def cal_utility_stage2(perceptual_precision,energy_consumption,latency,sinr):
    return perceptual_precision - 2 * energy_consumption - 1.5 * latency + 9.5 * (1 if sinr > 0.16 else 0)

def cal_plot_utility(perceptual_precision,energy_consumption,latency,sinr):
    return perceptual_precision - 2 * energy_consumption - 1.5 * latency + 9.5 * (1 if sinr > 0.22 else 0)

def cal_plot_utility_stage2(perceptual_precision,energy_consumption,latency,sinr):
    return perceptual_precision - 2 * energy_consumption - 1.5 * latency + 9.5 * (1 if sinr > 0.16 else 0)

def find_action_index(act_list, target_action):
    for idx in range(len(act_list)):
        if np.array_equal(act_list[idx], target_action):
            return idx
        return print("The corresponding action index was not found.")
