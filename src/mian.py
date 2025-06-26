import argparse
import os
import sys

from runner import Runner
from env import TrafficEnv
from arguments import get_common_args


if __name__ == '__main__':
    for i in range(1):
        qmix_args = get_common_args()

        # 创建环境
        parser = argparse.ArgumentParser()
        parser.add_argument("-R", "--render", action="store_true",
                            help="whether render while training or not")
        args = parser.parse_args()
        # Before the start, should check SUMO_HOME is in your environment variables
        if 'SUMO_HOME' in os.environ:
            tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
            sys.path.append(tools)
        else:
            sys.exit("please declare environment variable 'SUMO_HOME'")

        env = TrafficEnv("gui") if args.render else TrafficEnv()

        qmix_args.n_actions = 2
        qmix_args.n_agents = 4
        qmix_args.state_shape = 40
        qmix_args.obs_shape = 10
        qmix_args.episode_limit = 1200
        qmix_args.rnn_hidden_dim = 16
        qmix_args.hyper_hidden_dim = 64
        qmix_args.qmix_hidden_dim = 32
        qmix_args.lr = 5e-3
        qmix_args.epsilon = 0.02
        qmix_args.anneal_epsilon = 0.05
        qmix_args.min_epsilon = 0.02
        qmix_args.buffer_size = 3000
        qmix_args.epsilon_anneal_scale = ''
        qmix_args.train_steps = 1
        qmix_args.batch_size = 64
        qmix_args.performance_list = []
        qmix_args.episode_reward = []
        qmix_args.loss = []
        qmix_args.target_update_cycle = 10
        qmix_args.save_cycle = 10
        qmix_args.grad_norm_clip = 10
        qmix_args.cuda = False
        runner = Runner(env, qmix_args)
        runner.run(i)
        runner.plt()
        # TODO: 验证
        """if not args.evaluate:
            runner.run(i)
        else:
            win_rate, _ = runner.evaluate()
            print('The win rate of {} is  {}'.format(args.alg, win_rate))
            break"""
