"""
Script principal para entrenar agentes de RL en el entorno de parking.
Entrena modelos PPO y SAC para comparar desempeño.
"""

import os
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym
from parking_env import ParkingEnv
import argparse


def make_env(env_id: str, action_type: str, enable_noise: bool, rank: int = 0):
    """Crea un entorno con configuración específica."""
    def _init():
        env = gym.make(env_id, action_type=action_type, enable_noise=enable_noise)
        env = Monitor(env, filename=None, allow_early_resets=True)
        return env
    return _init


def train_ppo(
    total_timesteps: int = 100000,
    action_type: str = "continuous",
    enable_noise: bool = True,
    log_dir: str = "./logs/ppo",
    model_save_path: str = "./models/ppo_parking"
):
    """Entrena un modelo PPO."""
    print(f"Entrenando PPO con acción {action_type}, ruido: {enable_noise}")
    
    # Crear entorno
    env = DummyVecEnv([make_env("ParkingEnv-v0", action_type, enable_noise)])
    
    # Crear modelo PPO
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        verbose=1,
    )
    
    # Callbacks
    eval_callback = EvalCallback(
        env,
        best_model_save_path=f"{model_save_path}_best",
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=f"{model_save_path}_checkpoints",
        name_prefix="ppo_model"
    )
    
    # Verificar si tqdm y rich están disponibles para la barra de progreso
    try:
        import tqdm
        import rich
        use_progress_bar = True
    except ImportError:
        use_progress_bar = False
        print("Advertencia: tqdm/rich no disponibles. La barra de progreso estará desactivada.")
    
    # Entrenar
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=use_progress_bar
    )
    
    # Guardar modelo final
    model.save(model_save_path)
    print(f"Modelo PPO guardado en {model_save_path}")
    
    return model


def train_sac(
    total_timesteps: int = 100000,
    action_type: str = "continuous",
    enable_noise: bool = True,
    log_dir: str = "./logs/sac",
    model_save_path: str = "./models/sac_parking"
):
    """Entrena un modelo SAC."""
    print(f"Entrenando SAC con acción {action_type}, ruido: {enable_noise}")
    
    # Crear entorno
    env = DummyVecEnv([make_env("ParkingEnv-v0", action_type, enable_noise)])
    
    # Crear modelo SAC
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        ent_coef="auto",
        tensorboard_log=log_dir,
        verbose=1,
    )
    
    # Callbacks
    eval_callback = EvalCallback(
        env,
        best_model_save_path=f"{model_save_path}_best",
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=f"{model_save_path}_checkpoints",
        name_prefix="sac_model"
    )
    
    # Verificar si tqdm y rich están disponibles para la barra de progreso
    try:
        import tqdm
        import rich
        use_progress_bar = True
    except ImportError:
        use_progress_bar = False
        print("Advertencia: tqdm/rich no disponibles. La barra de progreso estará desactivada.")
    
    # Entrenar
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=use_progress_bar
    )
    
    # Guardar modelo final
    model.save(model_save_path)
    print(f"Modelo SAC guardado en {model_save_path}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Entrenar agentes RL para parking")
    parser.add_argument(
        "--algorithm",
        type=str,
        default="both",
        choices=["ppo", "sac", "both"],
        help="Algoritmo a entrenar"
    )
    parser.add_argument(
        "--action-type",
        type=str,
        default="continuous",
        choices=["continuous", "discrete"],
        help="Tipo de acción"
    )
    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="Desactivar ruido en el entorno"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100000,
        help="Número de timesteps de entrenamiento"
    )
    
    args = parser.parse_args()
    
    # Registrar el entorno
    gym.register(
        id="ParkingEnv-v0",
        entry_point="parking_env:ParkingEnv",
        max_episode_steps=500,
    )
    
    # Crear directorios
    os.makedirs("./logs", exist_ok=True)
    os.makedirs("./models", exist_ok=True)
    
    enable_noise = not args.no_noise
    
    # Entrenar modelos
    if args.algorithm in ["ppo", "both"]:
        train_ppo(
            total_timesteps=args.timesteps,
            action_type=args.action_type,
            enable_noise=enable_noise,
            log_dir=f"./logs/ppo_{args.action_type}_{'noise' if enable_noise else 'no_noise'}",
            model_save_path=f"./models/ppo_parking_{args.action_type}_{'noise' if enable_noise else 'no_noise'}"
        )
    
    if args.algorithm in ["sac", "both"]:
        train_sac(
            total_timesteps=args.timesteps,
            action_type=args.action_type,
            enable_noise=enable_noise,
            log_dir=f"./logs/sac_{args.action_type}_{'noise' if enable_noise else 'no_noise'}",
            model_save_path=f"./models/sac_parking_{args.action_type}_{'noise' if enable_noise else 'no_noise'}"
        )
    
    print("\nEntrenamiento completado!")
    print("Para visualizar resultados con TensorBoard:")
    print("  tensorboard --logdir ./logs")


if __name__ == "__main__":
    main()

