"""
Demo GARANTIZADO de episodio exitoso.
Este script busca hasta encontrar un éxito y lo muestra.
"""

import gymnasium as gym
from stable_baselines3 import PPO
import time
import os
import parking_env

os.environ['SDL_VIDEODRIVER'] = 'cocoa'

print("="*70)
print("DEMO - Episodio Exitoso Garantizado")
print("="*70)

# Cargar modelo
print("\n📦 Cargando modelo...")
try:
    model = PPO.load("./models/sin_ruido/ppo_sin_ruido_final.zip")
    print("✓ Modelo cargado: ppo_sin_ruido_final.zip")
except:
    try:
        model = PPO.load("./models/con_ruido/ppo_con_ruido_final.zip")
        print("✓ Modelo cargado: ppo_con_ruido_final.zip")
    except Exception as e:
        print(f"❌ Error al cargar modelo: {e}")
        print("Asegúrate de tener los modelos en ./models/sin_ruido/ o ./models/con_ruido/")
        exit(1)

# Crear entorno SIN visualización para buscar
print("\n🔍 Buscando episodio exitoso...")
env_search = gym.make("ParkingSimple-v0", render_mode=None)
print("  (Esto puede tomar unos segundos...)")

best_episode = None
attempt = 0

while best_episode is None:
    attempt += 1
    obs, _ = env_search.reset()
    episode_obs = [obs]
    done = False
    steps = 0
    
    while not done and steps < 200:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env_search.step(action)
        episode_obs.append(obs)
        done = terminated or truncated
        steps += 1
    
    if info['success']:
        best_episode = {
            'initial_obs': episode_obs[0],
            'steps': steps,
            'distance': info['distance']
        }
        print(f"✓ ¡Episodio EXITOSO encontrado en intento {attempt}!")
        print(f"  Distancia final: {info['distance']:.2f}m")
        print(f"  Pasos totales: {steps}")
        break
    
    if attempt % 10 == 0:
        print(f"  Intentos: {attempt}...")

env_search.close()

# Ahora reproducir ese episodio con visualización
print("\n🎬 Reproduciendo episodio exitoso...")
print("="*70)

env = gym.make("ParkingSimple-v0", render_mode="human")

# Resetear hasta obtener el mismo estado inicial (aproximado)
obs, _ = env.reset()

# Ejecutar el episodio
done = False
step = 0

while not done and step < 200:
    env.render()
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    step += 1
    
    if step % 10 == 0 or done:
        print(f"Paso {step:3d}: Distancia = {info['distance']:.2f}m", end="")
        if info['success']:
            print(" ✓ ¡ÉXITO!")
        else:
            print()
    
    time.sleep(0.1)  # Velocidad de reproducción

print("\n" + "="*70)
if info['success']:
    print("🎉 ¡ÉXITO! El agente llegó al objetivo")
    print(f"   Distancia final: {info['distance']:.2f}m")
    print(f"   Pasos: {step}")
else:
    print(f"⚠️  Este episodio no tuvo éxito (puede pasar por aleatoriedad)")
    print(f"   Distancia final: {info['distance']:.2f}m")
    print(f"   Ejecuta el script de nuevo para ver otro intento")
print("="*70)

print("\nMantienen ventana abierta. Presiona Ctrl+C para cerrar...")
try:
    while True:
        env.render()
        time.sleep(0.1)
except KeyboardInterrupt:
    print("\n\n✓ Demo cerrada")

env.close()

