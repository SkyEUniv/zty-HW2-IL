"""MuJoCo FetchReach-v4 behavior cloning course project.
Run: python fetchreach_bc.py {check,collect,train,evaluate,video,demo,all}
"""
from pathlib import Path
import argparse
import csv
import json
import time
from copy import deepcopy

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
ENV_ID = "FetchReach-v4"
HORIZON = 50
THRESHOLD = 0.05


def make_env(render_mode=None):
    import gymnasium as gym
    import gymnasium_robotics
    gym.register_envs(gymnasium_robotics)
    kwargs = {"max_episode_steps": HORIZON}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    if render_mode == "rgb_array":
        kwargs.update(width=640, height=480)
    return gym.make(ENV_ID, **kwargs)


def feature(obs):
    # Goal-relative position, scaled by a fixed length of 0.15 m.
    return ((obs["desired_goal"] - obs["achieved_goal"]) / 0.15).astype(np.float32)


def expert(obs):
    delta = obs["desired_goal"] - obs["achieved_goal"]
    xyz = np.clip(8.0 * delta, -1.0, 1.0)
    return np.r_[xyz, 0.0].astype(np.float32)


def learned_action(model, obs):
    xyz = np.clip(model.predict(feature(obs)[None, :])[0], -1.0, 1.0)
    return np.r_[xyz, 0.0].astype(np.float32)


def distance(obs):
    return float(np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"]))


def check():
    import mujoco
    env = make_env()
    try:
        obs, _ = env.reset(seed=0)
        print("MuJoCo version:", mujoco.__version__)
        print("Environment:", ENV_ID)
        print("Observation shape:", obs["observation"].shape)
        print("Action shape:", env.action_space.shape)
        print("Initial distance (m):", distance(obs))
        for _ in range(HORIZON):
            obs, _, terminated, truncated, info = env.step(expert(obs))
            if terminated or truncated:
                break
        print("Expert final distance (m):", distance(obs))
        print("Expert final success:", bool(info["is_success"]))
    finally:
        env.close()


def collect(episodes):
    env = make_env()
    x, y, episode_ids = [], [], []
    successes = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=ep)
            for _ in range(HORIZON):
                action = expert(obs)
                x.append(feature(obs))
                y.append(action[:3].copy())
                episode_ids.append(ep)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            successes.append(bool(info["is_success"]))
            if (ep + 1) % 50 == 0 or ep + 1 == episodes:
                print(f"Collected {ep + 1}/{episodes} trajectories")
    finally:
        env.close()
    np.savez_compressed(OUT / "demonstrations.npz", x=np.array(x), y=np.array(y),
                        episode=np.array(episode_ids))
    print(f"Samples: {len(x)} | Expert final success: {np.mean(successes):.1%}")


def train(epochs):
    from sklearn.neural_network import MLPRegressor
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(OUT / "demonstrations.npz") as data:
        x, y, ids = data["x"], data["y"], data["episode"]
    groups = np.unique(ids)
    rng = np.random.default_rng(2026)
    rng.shuffle(groups)
    split = max(1, int(len(groups) * 0.8))
    train_mask = np.isin(ids, groups[:split])
    val_mask = ~train_mask
    if not val_mask.any():
        raise ValueError("Collect at least 2 demonstration episodes.")
    model = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu",
                         solver="adam", batch_size=128, learning_rate_init=0.001,
                         random_state=42, max_iter=1, alpha=1e-5)
    train_losses, val_losses = [], []
    best, best_mse = None, np.inf
    for epoch in range(epochs):
        model.partial_fit(x[train_mask], y[train_mask])
        tm = float(np.mean((model.predict(x[train_mask]) - y[train_mask]) ** 2))
        vm = float(np.mean((model.predict(x[val_mask]) - y[val_mask]) ** 2))
        train_losses.append(tm)
        val_losses.append(vm)
        if vm < best_mse:
            best_mse, best = vm, deepcopy(model)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch+1:03d}: train MSE={tm:.6f}, val MSE={vm:.6f}")
    joblib.dump(best, OUT / "bc_model.joblib")
    np.savetxt(OUT / "training_loss.csv",
               np.column_stack([np.arange(1, epochs + 1), train_losses, val_losses]),
               header="epoch,train_mse,validation_mse", delimiter=",", comments="")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, epochs + 1), train_losses, label="Training")
    ax.plot(range(1, epochs + 1), val_losses, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Action MSE", yscale="log", title="BC training loss")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "training_loss.png", dpi=200)
    plt.close(fig)


def evaluate(episodes):
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = joblib.load(OUT / "bc_model.joblib")
    env = make_env()
    policies = ["Random", "Expert", "BC"]
    rows, curves = [], {}
    try:
        for policy in policies:
            curves[policy] = []
            for ep in range(episodes):
                seed = 100000 + ep  # disjoint from demonstration seeds
                obs, _ = env.reset(seed=seed)
                rng = np.random.default_rng(seed)
                errors = [distance(obs)]
                for _ in range(HORIZON):
                    if policy == "Random":
                        action = np.r_[rng.uniform(-1, 1, 3), 0].astype(np.float32)
                    elif policy == "Expert":
                        action = expert(obs)
                    else:
                        action = learned_action(model, obs)
                    obs, _, terminated, truncated, info = env.step(action)
                    errors.append(distance(obs))
                    if terminated or truncated:
                        break
                curves[policy].append(errors)
                rows.append(dict(policy=policy, seed=seed,
                                 final_error_m=errors[-1],
                                 final_success=int(bool(info["is_success"])),
                                 ever_success=int(min(errors) < THRESHOLD)))
    finally:
        env.close()

    with (OUT / "evaluation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for policy in policies:
        rr = [r for r in rows if r["policy"] == policy]
        errors = [r["final_error_m"] for r in rr]
        summary[policy] = {
            "episodes": episodes,
            "final_success_percent": 100 * float(np.mean([r["final_success"] for r in rr])),
            "ever_success_percent": 100 * float(np.mean([r["ever_success"] for r in rr])),
            "mean_final_error_m": float(np.mean(errors)),
            "std_final_error_m": float(np.std(errors)),
        }
    print(json.dumps(summary, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(policies, [summary[p]["final_success_percent"] for p in policies],
                color=["#9ca3af", "#3b82f6", "#10b981"])
    axes[0].set(ylabel="Final success rate (%)", ylim=(0, 105))
    for p in policies:
        arr = np.array([np.pad(c, (0, HORIZON + 1 - len(c)), mode="edge")
                        for c in curves[p]])
        axes[1].plot(np.arange(HORIZON + 1), arr.mean(axis=0), label=p)
    axes[1].axhline(THRESHOLD, ls="--", c="gray", label="Success threshold")
    axes[1].set(xlabel="Control step", ylabel="Mean distance (m)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "evaluation.png", dpi=200)
    plt.close(fig)


def render_policy(episodes, save_video):
    import joblib
    model = joblib.load(OUT / "bc_model.joblib")
    mode = "rgb_array" if save_video else "human"
    env = make_env(mode)
    writer = None
    try:
        if save_video:
            import imageio.v2 as imageio
            writer = imageio.get_writer(str(OUT / "demo.mp4"), fps=25,
                                        codec="libx264", pixelformat="yuv420p",
                                        quality=7)
        for ep in range(episodes):
            obs, _ = env.reset(seed=200000 + ep)
            if writer is not None:
                writer.append_data(env.render())
            for _ in range(HORIZON):
                obs, _, terminated, truncated, info = env.step(learned_action(model, obs))
                if writer is not None:
                    writer.append_data(env.render())
                else:
                    time.sleep(0.02)
                if terminated or truncated:
                    break
            print(f"Demo {ep+1}: final distance={distance(obs):.4f} m, "
                  f"success={bool(info['is_success'])}")
            if writer is not None:
                frame = env.render()
                for _ in range(25):
                    writer.append_data(frame)
            else:
                time.sleep(1)
    finally:
        if writer is not None:
            writer.close()
        env.close()
    if save_video:
        print("Saved video:", OUT / "demo.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "collect", "train",
                                         "evaluate", "video", "demo", "all"])
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if args.episodes is not None and not 2 <= args.episodes <= 10000:
        parser.error("--episodes must be between 2 and 10000")
    if not 1 <= args.epochs <= 1000:
        parser.error("--epochs must be between 1 and 1000")
    OUT.mkdir(exist_ok=True)
    if args.stage == "check":
        check()
    if args.stage in ("collect", "all"):
        collect(args.episodes or 200)
    if args.stage in ("train", "all"):
        train(args.epochs)
    if args.stage in ("evaluate", "all"):
        evaluate(args.episodes or 100)
    if args.stage == "video":
        render_policy(args.episodes or 5, True)
    if args.stage == "demo":
        render_policy(args.episodes or 5, False)


if __name__ == "__main__":
    main()
