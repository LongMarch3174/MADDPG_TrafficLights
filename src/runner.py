import numpy as np
import os
from rollout import RolloutWorker
from agent import Agents
from replay_buffer import ReplayBuffer
import matplotlib.pyplot as plt


class Runner:
    def __init__(self, env, args):
        self.env = env
        self.agents = Agents(args)
        self.rolloutWorker = RolloutWorker(env, self.agents, args)
        self.buffer = ReplayBuffer(args)
        self.args = args
        self.win_rates = []
        self.episode_rewards = []

        # 用来保存plt和pkl
        self.save_path = "results"
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

    def run(self, num):
        time_steps, train_steps, evaluate_steps = 0, 0, -1
        while time_steps < self.args.n_steps:
            print('Run {}, time_steps {}'.format(num, time_steps))
            # TODO: 验证
            """if time_steps // self.args.evaluate_cycle > evaluate_steps:
                win_rate, episode_reward = self.evaluate()
                # print('win_rate is ', win_rate)
                self.win_rates.append(win_rate)
                self.episode_rewards.append(episode_reward)
                self.plt(num)
                evaluate_steps += 1"""
            episodes = []
            # 收集self.args.n_episodes个episodes
            for episode_idx in range(self.args.n_episodes):
                episode, episode_reward, steps = self.rolloutWorker.generate_episode(episode_idx)
                episodes.append(episode)
                time_steps += steps
                # print(_)
            # episode的每一项都是一个(1, episode_len, n_agents, 具体维度)四维数组，下面要把所有episode的的obs拼在一起
            episode_batch = episodes[0]
            episodes.pop(0)
            for episode in episodes:
                for key in episode_batch.keys():
                    episode_batch[key] = np.concatenate((episode_batch[key], episode[key]), axis=0)

            self.buffer.store_episode(episode_batch)
            for train_step in range(self.args.train_steps):
                mini_batch = self.buffer.sample(min(self.buffer.current_size, self.args.batch_size))
                self.agents.train(mini_batch, train_steps)
                train_steps += 1
        # TODO: 验证
        """win_rate, episode_reward = self.evaluate()
        print('win_rate is ', win_rate)
        self.win_rates.append(win_rate)
        self.episode_rewards.append(episode_reward)"""

    def plt(self):
        # Plot the performance
        plt.style.use('ggplot')
        plt.figure(figsize=(10.8, 7.2), dpi=120)
        plt.plot(self.args.performance_list)
        plt.xlabel('# of Episodes')
        plt.ylabel('Average Traveling Time')
        plt.title('Performance of QMIX for controlling traffic lights')
        plt.savefig('./results/performance.png')

        plt.figure(figsize=(10.8, 7.2), dpi=120)
        plt.plot(self.args.episode_reward)
        plt.xlabel('# of Episodes')
        plt.ylabel('Rewards')
        plt.title('Episode Rewards')
        plt.savefig('./results/reward.png')

        plt.figure(figsize=(10.8, 7.2), dpi=120)
        plt.plot(self.args.loss)
        plt.xlabel('# of steps')
        plt.ylabel('loss')
        plt.savefig('./results/loss.png')
