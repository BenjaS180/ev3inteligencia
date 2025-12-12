"""
Entorno SUPER SIMPLIFICADO para estacionamiento - Versión que FUNCIONA.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any


class ParkingEnvSimple(gym.Env):
    """
    Versión ULTRA SIMPLIFICADA del entorno de estacionamiento.
    Objetivo: Solo llegar cerca del punto objetivo.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(self, render_mode: Optional[str] = None):
        super().__init__()
        
        self.render_mode = render_mode
        
        # Parámetros SUPER SIMPLIFICADOS
        self.max_speed = 2.0  # Muy lento
        self.max_acceleration = 1.0
        self.dt = 0.2  # Pasos más largos = más rápido
        self.max_steps = 200  # Menos pasos
        self.friction = 0.85  # Mucha fricción
        
        # Objetivo MUY PERMISIVO
        self.parking_tolerance = 1.0  # 1 metro es suficiente!
        self.world_size = 15.0
        
        # Espacio de acción: [aceleración_x, aceleración_y] DIRECTAS
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Espacio de observación: [x, y, vx, vy, dx, dy]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(6,),
            dtype=np.float32
        )
        
        # Estado
        self.state = None
        self.target_pos = np.array([0.0, 0.0], dtype=np.float32)
        self.steps = 0
        self.previous_distance = None
        
        # Para render
        self.screen = None
        self.clock = None
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        
        # Posición inicial CERCA del objetivo (3-5 metros)
        angle = self.np_random.uniform(0, 2 * np.pi)
        distance = self.np_random.uniform(3.0, 5.0)
        
        x = distance * np.cos(angle)
        y = distance * np.sin(angle)
        
        # Velocidades iniciales pequeñas
        vx = self.np_random.uniform(-0.1, 0.1)
        vy = self.np_random.uniform(-0.1, 0.1)
        
        self.state = np.array([x, y, vx, vy], dtype=np.float32)
        self.steps = 0
        self.previous_distance = np.sqrt(x**2 + y**2)
        
        return self._get_obs(), {}
    
    def step(self, action: np.ndarray):
        # Desempaquetar estado
        x, y, vx, vy = self.state
        
        # Aplicar acción DIRECTA (no hay orientación!)
        ax = action[0] * self.max_acceleration
        ay = action[1] * self.max_acceleration
        
        # Actualizar velocidades
        vx += ax * self.dt
        vy += ay * self.dt
        
        # Aplicar fricción
        vx *= self.friction
        vy *= self.friction
        
        # Limitar velocidad
        speed = np.sqrt(vx**2 + vy**2)
        if speed > self.max_speed:
            vx = vx * self.max_speed / speed
            vy = vy * self.max_speed / speed
        
        # Actualizar posición
        x += vx * self.dt
        y += vy * self.dt
        
        # Actualizar estado
        self.state = np.array([x, y, vx, vy], dtype=np.float32)
        self.steps += 1
        
        # Calcular recompensa SIMPLE
        distance = np.sqrt(x**2 + y**2)
        speed = np.sqrt(vx**2 + vy**2)
        
        reward = 0.0
        
        # Recompensa por acercarse
        if self.previous_distance is not None:
            progress = self.previous_distance - distance
            reward += progress * 5.0  # Recompensa grande por acercarse
        
        # Penalización por distancia
        reward -= distance * 0.3
        
        # Recompensa por estar cerca
        if distance < 2.0:
            reward += 5.0
        if distance < 1.0:
            reward += 10.0
        
        # Gran recompensa por llegar al objetivo
        terminated = False
        if distance < self.parking_tolerance and speed < 1.0:
            reward += 100.0
            terminated = True
        
        # Penalización por salir
        if abs(x) > self.world_size/2 or abs(y) > self.world_size/2:
            reward = -20.0
            terminated = True
        
        truncated = self.steps >= self.max_steps
        self.previous_distance = distance
        
        info = {
            "distance": distance,
            "speed": speed,
            "success": terminated and distance < self.parking_tolerance
        }
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def _get_obs(self):
        x, y, vx, vy = self.state
        dx = self.target_pos[0] - x
        dy = self.target_pos[1] - y
        
        return np.array([
            x / 10.0, y / 10.0,
            vx / self.max_speed, vy / self.max_speed,
            dx / 10.0, dy / 10.0
        ], dtype=np.float32)
    
    def render(self):
        if self.render_mode == "human":
            try:
                import pygame
                
                if self.screen is None:
                    pygame.init()
                    self.screen = pygame.display.set_mode((600, 600))
                    pygame.display.set_caption("Parking Simple")
                    self.clock = pygame.time.Clock()
                
                self.screen.fill((255, 255, 255))
                
                scale = 30
                center = 300
                
                # Objetivo
                pygame.draw.circle(self.screen, (0, 255, 0), 
                                 (center, center), int(self.parking_tolerance * scale), 3)
                
                # Vehículo
                x, y, vx, vy = self.state
                car_x = int(center + x * scale)
                car_y = int(center - y * scale)
                pygame.draw.circle(self.screen, (0, 0, 255), (car_x, car_y), 10)
                
                # Distancia
                dist = np.sqrt(x**2 + y**2)
                font = pygame.font.Font(None, 24)
                text = font.render(f"Distancia: {dist:.2f}m", True, (0, 0, 0))
                self.screen.blit(text, (10, 10))
                
                pygame.display.flip()
                self.clock.tick(30)
                
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
            except:
                pass
    
    def close(self):
        if self.screen is not None:
            try:
                import pygame
                pygame.quit()
            except:
                pass

# Registrar el entorno
gym.register(
    id="ParkingSimple-v0",
    entry_point="parking_env:ParkingEnvSimple",
    max_episode_steps=200,
)

