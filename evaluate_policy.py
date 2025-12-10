"""
Script para evaluar políticas entrenadas y generar visualizaciones.
"""

import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO, SAC
from parking_env import ParkingEnv
import argparse
try:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def make_env(env_id: str, action_type: str, enable_noise: bool, render_mode: str = None):
    """Crea un entorno con configuración específica."""
    def _init():
        env = gym.make(env_id, action_type=action_type, enable_noise=enable_noise, render_mode=render_mode)
        return env
    return _init


def evaluate_model(
    model_path: str,
    algorithm: str = "ppo",
    num_episodes: int = 10,
    action_type: str = "continuous",
    enable_noise: bool = False,
    render: bool = False,
    save_gif: bool = False
):
    """
    Evalúa un modelo entrenado.
    
    Args:
        model_path: Ruta al modelo guardado
        algorithm: Algoritmo usado ('ppo' o 'sac')
        num_episodes: Número de episodios a evaluar
        action_type: Tipo de acción
        enable_noise: Activar ruido
        render: Renderizar en tiempo real
        save_gif: Guardar GIF de un episodio
    """
    # Registrar entorno
    gym.register(
        id="ParkingEnv-v0",
        entry_point="parking_env:ParkingEnv",
        max_episode_steps=500,
    )
    
    # Crear entorno
    render_mode = "human" if render else None
    env = gym.make(
        "ParkingEnv-v0",
        action_type=action_type,
        enable_noise=enable_noise,
        render_mode=render_mode
    )
    
    # Cargar modelo
    if algorithm.lower() == "ppo":
        model = PPO.load(model_path, env=env)
    elif algorithm.lower() == "sac":
        model = SAC.load(model_path, env=env)
    else:
        raise ValueError(f"Algoritmo desconocido: {algorithm}")
    
    print(f"Evaluando modelo {model_path}")
    print(f"Algoritmo: {algorithm.upper()}, Episodios: {num_episodes}")
    
    # Obtener el entorno base para acceder al estado
    # Desenrollar todos los wrappers hasta llegar al entorno base
    env_base = env
    while hasattr(env_base, 'unwrapped'):
        env_base = env_base.unwrapped
    # También intentar acceder a través de .env si existe
    while hasattr(env_base, 'env'):
        env_base = env_base.env
    
    # Estadísticas
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    # Para guardar trayectoria del mejor episodio
    best_episode_reward = -np.inf
    best_trajectory = None
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_length = 0
        trajectory = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            # Guardar trayectoria - obtener estado del entorno base
            # El estado tiene formato [x, y, vx, vy, theta, omega]
            state = None
            if hasattr(env_base, 'state') and env_base.state is not None:
                state = env_base.state.copy() if hasattr(env_base.state, 'copy') else np.array(env_base.state)
            else:
                # Si no hay estado disponible, extraer de la observación
                # La observación tiene formato [x, y, vx, vy, theta, omega, dx, dy, dtheta]
                if isinstance(obs, np.ndarray) and len(obs) >= 6:
                    state = obs[:6].copy()  # Tomar los primeros 6 elementos
                else:
                    state = np.array([0, 0, 0, 0, 0, 0])  # Estado por defecto
            
            trajectory.append({
                "state": state,
                "action": action.copy() if isinstance(action, np.ndarray) else action,
                "reward": reward,
                "info": info.copy()
            })
            
            if render:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if info.get("parked", False):
            success_count += 1
        
        # Guardar mejor episodio
        if episode_reward > best_episode_reward:
            best_episode_reward = episode_reward
            best_trajectory = trajectory
        
        print(f"Episodio {episode + 1}: Recompensa = {episode_reward:.2f}, "
              f"Longitud = {episode_length}, "
              f"Éxito = {info.get('parked', False)}")
    
    # Estadísticas finales
    print("\n" + "="*50)
    print("RESULTADOS DE EVALUACIÓN")
    print("="*50)
    print(f"Recompensa promedio: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Longitud promedio: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print(f"Tasa de éxito: {success_count}/{num_episodes} ({100*success_count/num_episodes:.1f}%)")
    print(f"Mejor recompensa: {np.max(episode_rewards):.2f}")
    print(f"Peor recompensa: {np.min(episode_rewards):.2f}")
    
    # Guardar GIF si se solicita
    if save_gif and best_trajectory is not None:
        save_trajectory_gif(best_trajectory, model_path)
    
    env.close()
    
    return {
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "success_rate": success_count / num_episodes,
        "best_trajectory": best_trajectory
    }


def save_trajectory_gif(trajectory, model_path):
    """Guarda un GIF de la trayectoria del episodio."""
    if not MATPLOTLIB_AVAILABLE:
        print("Matplotlib no está disponible. No se puede generar GIF.")
        return
    
    print("\nGenerando GIF de la trayectoria...")
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Configurar límites
    world_size = 20.0
    ax.set_xlim(-world_size/2 - 1, world_size/2 + 1)
    ax.set_ylim(-world_size/2 - 1, world_size/2 + 1)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title("Trayectoria del Vehículo - Estacionamiento")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    
    # Dibujar área objetivo
    target_rect = patches.Rectangle(
        (-0.5, -0.5), 1.0, 1.0,
        linewidth=2, edgecolor='green', facecolor='lightgreen', alpha=0.5
    )
    ax.add_patch(target_rect)
    ax.plot(0, 0, 'go', markersize=10, label='Objetivo')
    
    # Preparar datos para animación
    x_positions = [t["state"][0] for t in trajectory]
    y_positions = [t["state"][1] for t in trajectory]
    thetas = [t["state"][4] for t in trajectory]
    
    # Dibujar trayectoria completa
    ax.plot(x_positions, y_positions, 'b-', alpha=0.3, linewidth=1, label='Trayectoria')
    
    # Elementos animados
    car_patch = patches.Rectangle((0, 0), 1.0, 0.5, angle=0, 
                                   linewidth=2, edgecolor='blue', facecolor='lightblue')
    ax.add_patch(car_patch)
    
    direction_line, = ax.plot([], [], 'r-', linewidth=2, label='Dirección')
    
    def animate(frame):
        if frame < len(trajectory):
            x, y = x_positions[frame], y_positions[frame]
            theta = thetas[frame]
            
            # Actualizar posición del auto
            car_patch.set_xy((x - 0.5, y - 0.25))
            car_patch.angle = np.degrees(theta)
            
            # Actualizar línea de dirección
            dx = 0.5 * np.cos(theta)
            dy = 0.5 * np.sin(theta)
            direction_line.set_data([x, x + dx], [y, y + dy])
        
        return car_patch, direction_line
    
    # Crear animación
    anim = FuncAnimation(
        fig, animate, frames=len(trajectory),
        interval=50, blit=True, repeat=True
    )
    
    # Guardar GIF
    gif_path = model_path.replace(".zip", "_trajectory.gif")
    anim.save(gif_path, writer='pillow', fps=20)
    print(f"GIF guardado en: {gif_path}")
    
    plt.close()


def compare_models(model_paths, algorithm_names, num_episodes=10):
    """Compara múltiples modelos."""
    results = []
    
    for model_path, alg_name in zip(model_paths, algorithm_names):
        print(f"\n{'='*50}")
        print(f"Evaluando {alg_name}")
        print(f"{'='*50}")
        
        # Inferir tipo de acción y ruido del nombre del archivo
        action_type = "continuous" if "discrete" not in model_path else "discrete"
        enable_noise = "no_noise" not in model_path
        
        result = evaluate_model(
            model_path=model_path,
            algorithm=alg_name.lower(),
            num_episodes=num_episodes,
            action_type=action_type,
            enable_noise=enable_noise,
            render=False,
            save_gif=False
        )
        results.append({
            "name": alg_name,
            "path": model_path,
            "results": result
        })
    
    # Comparar resultados
    print("\n" + "="*50)
    print("COMPARACIÓN DE MODELOS")
    print("="*50)
    
    for r in results:
        print(f"\n{r['name']}:")
        print(f"  Recompensa promedio: {np.mean(r['results']['episode_rewards']):.2f}")
        print(f"  Tasa de éxito: {r['results']['success_rate']*100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Evaluar políticas entrenadas")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Ruta al modelo a evaluar"
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="ppo",
        choices=["ppo", "sac"],
        help="Algoritmo usado"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Número de episodios a evaluar"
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
        help="Desactivar ruido"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Renderizar en tiempo real"
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Guardar GIF de la trayectoria"
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        help="Comparar múltiples modelos (formato: algoritmo1:ruta1 algoritmo2:ruta2)"
    )
    
    args = parser.parse_args()
    
    if args.compare:
        # Modo comparación
        model_paths = []
        algorithm_names = []
        for item in args.compare:
            alg, path = item.split(":")
            model_paths.append(path)
            algorithm_names.append(alg)
        compare_models(model_paths, algorithm_names, args.episodes)
    else:
        # Evaluación simple
        evaluate_model(
            model_path=args.model,
            algorithm=args.algorithm,
            num_episodes=args.episodes,
            action_type=args.action_type,
            enable_noise=not args.no_noise,
            render=args.render,
            save_gif=args.save_gif
        )


if __name__ == "__main__":
    main()

