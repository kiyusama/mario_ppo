import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gymnasium as gym
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    ResizeObservation,
)
from nes_py.wrappers import JoypadSpace

from mario_ppo.model import ActorCriticCNN
from mario_ppo.buffer import RolloutBuffer


WIDTH = 84
HEIGHT = 84
NUM_FRAMES = 4

# ハイパーパラメータ
SEED = 123
TOTAL_STEPS = 5000000
ROLLOUT_INTERVAL = 512
SAVE_INTERVAL = 10000
LR = 0.0001
GAMMA = 0.99
LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
EPOCHS = 10
MINIBATCH_SIZE = 64
MAX_GRAD_NORM = 0.5
FRAME_SKIP = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env():
    env = gym.make("SuperMarioBros-1-1-v0", render_mode="human")
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MaxAndSkipObservation(env, skip=FRAME_SKIP)
    env = GrayscaleObservation(env)
    env = ResizeObservation(env, (WIDTH, HEIGHT))
    env = FrameStackObservation(env, NUM_FRAMES)
    return env


def compute_gae(buffer, last_value):
    advantages = torch.zeros_like(buffer.values)
    rollout_size = len(buffer)
    gae = 0.0
    # 後ろから計算していく
    for t in reversed(range(rollout_size)):
        next_value = last_value if t == rollout_size - 1 else buffer.values[t + 1]
        # doneなら次状態の価値を0にする
        not_done = 1.0 - buffer.dones[t]

        delta = buffer.rewards[t] + GAMMA * next_value * not_done - buffer.values[t]
        gae = delta + GAMMA * LAMBDA * not_done * gae
        advantages[t] = gae

    returns = advantages + buffer.values  # criticの学習対象
    return advantages, returns


def update_model(model, optimizer, criterion, buffer, advantages, returns):
    obs = buffer.obs
    actions = buffer.actions
    old_log_probs = buffer.log_probs

    # advantageの正規化
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    rollout_size = len(buffer)

    # ログ用の損失
    total_actor_loss = 0.0
    total_critic_loss = 0.0
    total_entropy = 0.0
    num_updates = 0

    # EPOCHS回のミニバッチ学習
    for _ in range(EPOCHS):
        indices = torch.randperm(rollout_size)
        for start in range(0, rollout_size, MINIBATCH_SIZE):
            mb = indices[start : start + MINIBATCH_SIZE]

            logits, values = model(obs[mb])
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions[mb])
            entropy = dist.entropy().mean()
            values = values.squeeze(-1)

            # actorの損失
            ratio = torch.exp(new_log_probs - old_log_probs[mb])
            surr1 = ratio * advantages[mb]
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * advantages[mb]
            actor_loss = -torch.min(surr1, surr2).mean()

            # criticの損失
            critic_loss = criterion(values, returns[mb])

            loss = actor_loss + VALUE_COEF * critic_loss - ENTROPY_COEF * entropy

            # 更新
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            total_entropy += entropy.item()
            num_updates += 1

    return {
        "actor_loss": total_actor_loss / num_updates,
        "critic_loss": total_critic_loss / num_updates,
        "entropy": total_entropy / num_updates,
    }


def train():
    env = make_env()
    act_dim = env.action_space.n
    obs_shape = env.observation_space.shape  

    model = ActorCriticCNN(NUM_FRAMES, act_dim, WIDTH, HEIGHT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    buffer = RolloutBuffer(ROLLOUT_INTERVAL, obs_shape, device)
    writer = SummaryWriter(log_dir="logs")

    # モデルの重み保存先
    save_dir = Path("models")
    save_dir.mkdir(exist_ok=True)

    steps = 0
    episodes = 0
    ep_reward = 0.0

    obs, _ = env.reset(seed=SEED)
    pbar = tqdm(total=TOTAL_STEPS)
    while steps < TOTAL_STEPS:
        obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0

        # actionの選択
        with torch.no_grad():
            logits, value = model(obs_tensor.unsqueeze(0))
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        next_obs, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        # bufferに保存 (ロールアウト内の位置に直接書き込む)
        buffer.add(
            steps % ROLLOUT_INTERVAL,
            obs_tensor, action.squeeze(), log_prob.squeeze(), value.squeeze(), reward, done,
        )

        obs = next_obs
        ep_reward += reward


        if done:
            # エピソードの結果をログ
            writer.add_scalar("episode/reward", ep_reward, steps)
            ep_reward = 0.0
            obs, _ = env.reset()

        # 一定のstepが貯まったら更新
        if (steps + 1) % ROLLOUT_INTERVAL == 0:
            # 最後のvalueを出す
            with torch.no_grad():
                next_obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device) / 255.0
                _, last_value = model(next_obs_tensor.unsqueeze(0))

            advantages, returns = compute_gae(buffer, last_value.squeeze())
            losses = update_model(model, optimizer, criterion, buffer, advantages, returns)

            # 学習の損失をログに
            writer.add_scalar("loss/actor", losses["actor_loss"], steps)
            writer.add_scalar("loss/critic", losses["critic_loss"], steps)
            writer.add_scalar("loss/entropy", losses["entropy"], steps)

        # 重みの保存
        if (steps + 1) % SAVE_INTERVAL == 0:
            save_path = save_dir / f"model_{steps + 1}.pth"
            torch.save(model.state_dict(), save_path)

        steps += 1
        pbar.update(1)

    pbar.close()
    save_path = save_dir / f"model_{steps}.pth"
    torch.save(model.state_dict(), save_path)

    env.close()
    writer.close()


if __name__ == "__main__":
    train()
