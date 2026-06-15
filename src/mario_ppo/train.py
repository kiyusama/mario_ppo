import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import gymnasium as gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation, ResizeObservation
from nes_py.wrappers import JoypadSpace

from mario_ppo.model import ActorCriticCNN
from mario_ppo.buffer import RolloutBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4

# ハイパーパラメータ
TOTAL_STEPS = 100000
LR = 0.001
SEED = 123


def make_env():
    env = gym.make("SuperMarioBros-1-1-v0", render_mode="rgb_array")
    env = JoypadSpace(env, COMPLEX_MOVEMENT)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (WIDTH, HEIGHT))
    env = FrameStackObservation(env, NUM_FRAMES)
    return env


def train():
    env = make_env()
    act_dim = env.action_space.n

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    buffer = RolloutBuffer()
    writer = SummaryWriter()

    steps = 0
    episodes = 0
    obs, _ = env.reset(seed=SEED)
    while steps < TOTAL_STEPS:
        steps += 1

    env.close()
    writer.close()


if __name__ == "__main__":
    train()
