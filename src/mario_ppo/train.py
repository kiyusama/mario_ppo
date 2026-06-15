import torch
import gymnasium as gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from mario_ppo.model import ActorCriticCNN
from mario_ppo.buffer import RolloutBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train():


if __name__ == "__main__":
    train()
