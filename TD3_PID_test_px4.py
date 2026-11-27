#!/usr/bin/env python3
import argparse
import numpy as np
import torch

import TD3_network as TD3_network


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="TD3")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--max_timesteps", default=700, type=int)
    parser.add_argument("--model_path", required=True, type=str, help="Directory containing the original trained actor file")

    parser.add_argument("--transformer_path", required=True, help="Original trained predictor checkpoint")

    # 实船安全参数
    parser.add_argument("--dry_run", default=True, type=str2bool)
    parser.add_argument("--auto_arm", default=False, type=str2bool)
    parser.add_argument("--max_thrust", default=0.05, type=float)
    parser.add_argument("--desired_surge", default=0.3, type=float)
    parser.add_argument("--desired_yaw", default=0.0, type=float)
    parser.add_argument("--require_gps_for_live", default=True, type=str2bool)

    args = parser.parse_args()

    print("---------------------------------------")
    print("Policy: TD3 PX4 REAL TEST MODE")
    print("---------------------------------------")
    print(f"dry_run={args.dry_run}")
    print(f"auto_arm={args.auto_arm}")
    print(f"max_thrust={args.max_thrust}")
    print(f"desired_surge={args.desired_surge}")
    print(f"desired_yaw={args.desired_yaw}")
    print(f"require_gps_for_live={args.require_gps_for_live}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    state_dim = 130
    action_dim = 6

    max_action = 0.05
    min_action = -max_action * np.ones(action_dim)
    max_action_vec = max_action * np.ones(action_dim)

    policy = TD3_network.TD3(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
        discount=0.99,
        tau=0.0005,
        policy_noise=0.0,
        noise_clip=0.0,
        policy_freq=2
    )

    # 使用 CPU 映射加载 GPU 训练模型
    policy.load_actor(args.model_path)
    print("======== TD3 Model Loaded ========")

    import usv_pid_test_env_px4 as usv_pid_test_env
    env = usv_pid_test_env.GameState(
        transformer_path=args.transformer_path,
        dry_run=args.dry_run,
        auto_arm=args.auto_arm,
        max_thrust=args.max_thrust,
        desired_surge_default=args.desired_surge,
        desired_yaw_default=args.desired_yaw,
        require_gps_for_live=args.require_gps_for_live,
    )

    episode_num = 1

    try:
        for episode in range(episode_num):
            print(f"\n========== PX4 Test Episode {episode} ==========")

            state = env.reset()
            episode_reward = 0.0

            for t in range(args.max_timesteps):
                state_input = state.reshape(1, -1)

                action = policy.select_action(state_input)
                action = np.clip(action, min_action, max_action_vec)

                reward, next_state, done = env.game_step(
                    time_step=0.1,
                    action=action
                )

                state = next_state
                episode_reward += reward
                if done:
                    break

#

            print(f"PX4 Test Episode Reward: {episode_reward:.3f}")

    except KeyboardInterrupt:
        print("KeyboardInterrupt, stopping...")

    finally:
        env.close()

    print("======== PX4 Test Finished ========")


if __name__ == "__main__":
    main()
