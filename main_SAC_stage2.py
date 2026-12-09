from Function.function import get_the_action_map, cal_h
from jammer.jammer import *
from parameter_setting import parameter_setting as ps
from algorithm.SAC import *
from Function import function as f
from Env.env import *
from parameter_setting.parameter_setting import device_num
from saveandplot import SaveAndPlot as SP
from tqdm import *

def main():
    init_params, action_init_params, state_init_params, utility_init_params = f.get_init_params()
    for i in range(ps.device_num):
        init_params[2][i] = Env()  # Initialize the environment.
        init_params[0][i] = SAC(ps.state_num_SAC, ps.action_num_SAC)  # Initialize the agent.
    envs_list = init_params[2]
    agents_list = init_params[0]

    save_array = ps.save_array
    action_map = f.get_the_action_map(ps.powerSet_SAC, ps.channelSet_SAC, ps.ComSet_SAC)

    jammer_agnet = Jammer(ps.jam_state_num, ps.jam_action_num)

    for episode in range(ps.EPISODE):
        for i in range(ps.device_num):
            agents_list[i].reset_parameters()
            init_params[3][i] = ps.state_init_SAC

        agents_state_list = init_params[3]
        jammer_agnet.reset()
        jammer_state = ps.jam_state_init

        for time_step in tqdm(range(ps.TIME_STEP)):
            ############
            Tx2End_dis = f.cal_distance(ps.End_Coo, ps.Tx_Coo_stage2, device_num)  # Distance from each device to the stage-2 edge server.
            for i in range(ps.device_num):
               init_params[4][i] = agents_list[i].choose_action(agents_state_list[i])
               init_params[1][i] = action_map[init_params[4][i]]


            actions_idx_list = init_params[4]
            actions_list = init_params[1]
            h_list = f.cal_h(Tx2End_dis, ps.device_num)

            ###########

            ###########
            for i in range(ps.device_num):
                init_params[5][i], utility_init_params[0][i],utility_init_params[1][i], utility_init_params[2][i] = envs_list[i].start(agents_state_list[i], actions_list[i], jammer_state, time_step,h_list[i])

            agents_next_state_list = init_params[5]
            utility_list = utility_init_params[0]
            utility_plot_list = utility_init_params[1]
            performance_list = utility_init_params[2]


            ###########

            ###########
            for i in range(ps.device_num):
                agents_list[i].buffer.add(agents_state_list[i], actions_idx_list[i], utility_list[i], agents_next_state_list[i], ps.done)
                if len(agents_list[i].buffer) > ps.batch_size:
                    trans_dict = agents_list[i].buffer.sample(ps.batch_size)
                    agents_list[i].update(trans_dict)
            ###########

            jammer_agnet.learn(jammer_state, actions_list[0][1])
            next_jam_channel, next_jam_power = jammer_agnet.choose_action(jammer_state, time_step)

            agents_state_list = agents_next_state_list

            jammer_state = [next_jam_channel,next_jam_power]

            ave_latency, ave_energy_consumption, ave_perceptual_precision, ave_utility = f.cal_mean_performance(performance_list)
            save_array['latency'][episode, time_step] = ave_latency
            save_array['energy_consumption'][episode, time_step] = ave_energy_consumption
            save_array['perceptual_precision'][episode, time_step] = ave_perceptual_precision
            save_array['utility'][episode, time_step] = ave_utility

    SP.save_to_mat_SAC(save_array)
    SP.plot_metrics(save_array)

if __name__ == '__main__':
    main()


