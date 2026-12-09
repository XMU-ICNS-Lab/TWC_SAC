from sympy.physics.units import energy

from Function import function as f
from parameter_setting import parameter_setting as ps


class Env:
    def __init__(self):
        self.times_step = 0

    def start(self,state,action,jam_state,time_step,h):
        data, _, _, _, _ = state  # Data size, channel gain, previous energy, latency, and perceptual accuracy.
        power, channel, Com_choose = action
        Com_choose = int(Com_choose)

        jam_power, jam_channel = jam_state
        jam_gain = f.cal_jam_h(ps.Jam_Coo,ps.Tx_Coo)
        interference_jam = f.cal_interference_jam(jam_gain, channel, jam_channel, jam_power)

        sinr = f.cal_Sinr(power, h, interference_jam)
        data = f.cal_data(Com_choose)

        latency,trans_latency = f.cal_latency(data,sinr,Com_choose ,ps.perceptual_latency_list,ps.packet_once_number)  # Unit: seconds.
        energy_consumption = f.cal_energy_consumption(power,trans_latency)
        perceptual_precision = f.cal_perceptual_precision(Com_choose,ps.perceptual_acc_list)

        # utility = f.cal_utility_dqn_stage2(perceptual_precision, energy_consumption, latency, sinr)
        utility = f.cal_utility_stage2(perceptual_precision, energy_consumption, latency,sinr)

        utility_plot = f.cal_plot_utility_stage2(perceptual_precision,energy_consumption,latency,sinr)

        performance = {'latency': latency, 'energy_consumption': energy_consumption,
                       'perceptual_precision': perceptual_precision, 'utility': utility_plot}
        #print(performance)
        next_state = [data,h,energy_consumption,latency, perceptual_precision]


        return next_state,utility,utility_plot,performance


