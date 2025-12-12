"""
Script de evaluación y pruebas para el proyecto de estacionamiento.
Incluye generación de GIFs y métricas de evaluación.
"""

import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from typing import List, Tuple

# Importar entorno personalizado
import parking_env


def evaluate_model(model_path: str, n_episodes: int = 50, render: bool = False, save_gif: bool = False):
    """
    Evalúa un modelo entrenado y genera estadísticas.
    
    Args:
        model_path: Ruta al modelo .zip
        n_episodes: Número de episodios a evaluar
        render: Si True, renderiza los episodios
        save_gif: Si True, guarda un GIF del mejor episodio
    """
    print("="*70)
    print("EVALUACIÓN DEL MODELO")
    print("="*70)
    
    # Cargar modelo
    print(f"\n📦 Cargando modelo: {model_path}")
    try:
        model = PPO.load(model_path)
    except Exception as e:
        print(f"❌ Error al cargar modelo: {e}")
        return None
    
    # Crear entorno
    render_mode = "human" if render else None
    env = gym.make("ParkingSimple-v0", render_mode=render_mode)
    
    print(f"\n📊 Evaluando {n_episodes} episodios...")
    print("-"*70)
    
    # Métricas
    successes = 0
    distances = []
    steps_list = []
    rewards_list = []
    
    best_episode = None
    best_success = False
    min_distance = float('inf')
    
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        episode_reward = 0
        frames = [] if save_gif else None
        
        while not done and steps < 200:
            if render:
                env.render()
            
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
            
            if save_gif and frames is not None:
                # Capturar frame si necesitamos GIF
                pass
        
        dist = info['distance']
        success = info['success']
        
        if success:
            successes += 1
            if not best_success or dist < min_distance:
                best_episode = ep
                best_success = True
                min_distance = dist
        elif not best_success and dist < min_distance:
            best_episode = ep
            min_distance = dist
        
        distances.append(dist)
        steps_list.append(steps)
        rewards_list.append(episode_reward)
        
        if ep < 10 or success:
            status = "✓ ÉXITO" if success else f"✗ {dist:.2f}m"
            print(f"Episodio {ep+1:2d}: {status:15s} | Pasos: {steps:3d}")
    
    env.close()
    
    # Calcular estadísticas
    success_rate = successes / n_episodes * 100
    avg_distance = np.mean(distances)
    std_distance = np.std(distances)
    avg_steps = np.mean(steps_list)
    avg_reward = np.mean(rewards_list)
    
    print("-"*70)
    print(f"\n📈 RESULTADOS:")
    print(f"  🎯 Tasa de éxito:       {successes}/{n_episodes} ({success_rate:.1f}%)")
    print(f"  📏 Distancia promedio:  {avg_distance:.2f}m ± {std_distance:.2f}m")
    print(f"  📏 Distancia mínima:    {np.min(distances):.2f}m")
    print(f"  ⏱️  Pasos promedio:      {avg_steps:.1f}")
    print(f"  🎁 Recompensa promedio: {avg_reward:.1f}")
    
    # Generar gráficos
    generate_plots(distances, steps_list, rewards_list, successes, n_episodes, model_path)
    
    print("\n" + "="*70)
    
    return {
        'success_rate': success_rate,
        'avg_distance': avg_distance,
        'min_distance': np.min(distances),
        'avg_steps': avg_steps,
        'avg_reward': avg_reward
    }


def generate_plots(distances, steps_list, rewards_list, successes, n_episodes, model_name):
    """Genera gráficos de evaluación."""
    print("\n📊 Generando gráficos...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Histograma de distancias
    axes[0, 0].hist(distances, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(1.0, color='red', linestyle='--', linewidth=2, label='Tolerancia (1.0m)')
    axes[0, 0].set_xlabel('Distancia final (m)', fontsize=11)
    axes[0, 0].set_ylabel('Frecuencia', fontsize=11)
    axes[0, 0].set_title('Distribución de Distancias Finales', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Histograma de pasos
    axes[0, 1].hist(steps_list, bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Número de pasos', fontsize=11)
    axes[0, 1].set_ylabel('Frecuencia', fontsize=11)
    axes[0, 1].set_title('Distribución de Pasos por Episodio', fontsize=12, fontweight='bold')
    axes[0, 1].grid(alpha=0.3)
    
    # Tasa de éxito (gráfico de torta)
    success_counts = [successes, n_episodes - successes]
    colors = ['#4CAF50', '#FF5252']
    axes[1, 0].pie(success_counts, labels=['Éxito', 'Fallo'], 
                   autopct='%1.1f%%', colors=colors, startangle=90,
                   textprops={'fontsize': 11, 'fontweight': 'bold'})
    axes[1, 0].set_title('Tasa de Éxito', fontsize=12, fontweight='bold')
    
    # Recompensas por episodio
    axes[1, 1].plot(rewards_list, marker='o', linestyle='-', markersize=3, alpha=0.7, color='blue')
    axes[1, 1].axhline(np.mean(rewards_list), color='red', linestyle='--', 
                       linewidth=2, label=f'Promedio: {np.mean(rewards_list):.1f}')
    axes[1, 1].set_xlabel('Episodio', fontsize=11)
    axes[1, 1].set_ylabel('Recompensa total', fontsize=11)
    axes[1, 1].set_title('Recompensas por Episodio', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.suptitle(f'Evaluación: {os.path.basename(model_name)}', 
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Guardar con nombre descriptivo
    model_basename = os.path.basename(model_name).replace('.zip', '')
    output_file = f'evaluation_{model_basename}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  ✓ Gráficos guardados: {output_file}")
    plt.close()


def compare_models(models: List[Tuple[str, str]], n_episodes: int = 50):
    """
    Compara múltiples modelos.
    
    Args:
        models: Lista de tuplas (nombre, ruta_modelo)
        n_episodes: Episodios para evaluar cada modelo
    """
    print("="*70)
    print("COMPARACIÓN DE MODELOS")
    print("="*70)
    
    results = {}
    
    for name, path in models:
        print(f"\n📦 Evaluando: {name}")
        result = evaluate_model(path, n_episodes, render=False, save_gif=False)
        if result:
            results[name] = result
    
    # Tabla comparativa
    print("\n" + "="*70)
    print("📊 COMPARACIÓN DE RESULTADOS")
    print("="*70)
    print(f"{'Modelo':<25} | {'Éxito':>7} | {'Dist':>7} | {'Pasos':>7} | {'Recompensa':>10}")
    print("-"*70)
    
    for name, result in results.items():
        print(f"{name:<25} | {result['success_rate']:6.1f}% | "
              f"{result['avg_distance']:6.2f}m | "
              f"{result['avg_steps']:6.1f} | "
              f"{result['avg_reward']:9.1f}")
    
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluar modelos de estacionamiento")
    parser.add_argument(
        "--model",
        type=str,
        help="Ruta al modelo a evaluar"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Número de episodios"
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Renderizar episodios"
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Guardar GIF del mejor episodio"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Comparar ambos modelos (con y sin ruido)"
    )
    
    args = parser.parse_args()
    
    if args.compare:
        # Comparar las dos configuraciones
        models = [
            ("Sin Ruido", "./models/sin_ruido/ppo_sin_ruido_final.zip"),
            ("Con Ruido (Bonus)", "./models/con_ruido/ppo_con_ruido_final.zip"),
        ]
        compare_models(models, args.episodes)
    elif args.model:
        evaluate_model(args.model, args.episodes, args.render, args.save_gif)
    else:
        print("❌ Debes especificar --model o --compare")
        print("\nEjemplos:")
        print("  python3 evaluate_policy.py --model ./models_simple/modelo_final.zip")
        print("  python3 evaluate_policy.py --compare --episodes 50")
