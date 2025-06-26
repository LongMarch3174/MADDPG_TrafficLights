import torch
import torch.nn as nn
import torch.nn.functional as F


class RNN(nn.Module):
    def __init__(self, input_shape, args):
        super(RNN, self).__init__()
        self.args = args

        self.fc1 = nn.Linear(input_shape, args.rnn_hidden_dim)
        self.rnn = nn.GRUCell(args.rnn_hidden_dim, args.rnn_hidden_dim)
        self.fc2 = nn.Linear(args.rnn_hidden_dim, args.n_actions)

    def forward(self, obs, hidden_state):
        x = F.relu(self.fc1(obs))

        h_in = hidden_state.reshape(-1, self.args.rnn_hidden_dim)
        hidden = self.rnn(x, h_in)

        q_value = self.fc2(hidden)

        return q_value, hidden


class QMixNet(nn.Module):
    def __init__(self, args):
        super(QMixNet, self).__init__()
        self.args = args

        self.hyper_w1 = nn.Sequential(
            nn.Linear(args.state_shape, args.hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(args.hyper_hidden_dim, args.n_agents * args.qmix_hidden_dim),
        )
        self.hyper_w2 = nn.Sequential(
            nn.Linear(args.state_shape, args.hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(args.hyper_hidden_dim, args.qmix_hidden_dim),
        )

        self.hyper_b1 = nn.Linear(args.state_shape, args.qmix_hidden_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(args.state_shape, args.qmix_hidden_dim),
            nn.ReLU(),
            nn.Linear(args.qmix_hidden_dim, 1)
        )

    def forward(self, q_value, states):
        episode_num = q_value.size(0)
        q_value = q_value.view(-1, 1, self.args.n_agents)
        states = states.view(-1, self.args.state_shape)

        w1 = torch.abs(self.hyper_w1(states))
        b1 = self.hyper_b1(states)

        w1 = w1.view(-1, self.args.n_agents, self.args.qmix_hidden_dim)
        b1 = b1.view(-1, 1, self.args.qmix_hidden_dim)

        hidden = F.elu(torch.bmm(q_value, w1) + b1)

        w2 = torch.abs(self.hyper_w2(states))
        b2 = self.hyper_b2(states)

        w2 = w2.view(-1, self.args.qmix_hidden_dim, 1)
        b2 = b2.view(-1, 1, 1)

        q_total = torch.bmm(hidden, w2) + b2
        q_total = q_total.view(episode_num, -1, 1)

        return q_total
