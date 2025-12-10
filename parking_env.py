"""
Entorno personalizado de Gymnasium para estacionar un auto en 2D.
ParkingEnv-v0: Entorno de aprendizaje por refuerzo para parking.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any


class ParkingEnv(gym.Env):
    """
    Entorno para estacionar un auto en 2D.
    
    El agente controla un vehículo que debe estacionarse en una posición objetivo
    con una orientación específica.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        action_type: str = "continuous",
        enable_noise: bool = True,
        wind_strength: float = 0.1,
        friction_variation: float = 0.1,
        sensor_noise: float = 0.05,
    ):
        """
        Inicializa el entorno de parking.
        
        Args:
            render_mode: Modo de renderizado ('human', 'rgb_array', None)
            action_type: Tipo de acción ('continuous' o 'discrete')
            enable_noise: Activar ruido en el entorno
            wind_strength: Fuerza del viento lateral
            friction_variation: Variación de fricción
            sensor_noise: Ruido en las observaciones
        """
        super().__init__()
        
        self.render_mode = render_mode
        self.action_type = action_type
        self.enable_noise = enable_noise
        self.wind_strength = wind_strength
        self.friction_variation = friction_variation
        self.sensor_noise = sensor_noise
        
        # Parámetros físicos del vehículo
        self.max_speed = 5.0  # m/s
        self.max_angular_velocity = 2.0  # rad/s
        self.max_acceleration = 2.0  # m/s²
        self.max_steering = 0.5  # rad
        
        # Parámetros del entorno
        self.world_size = 20.0  # Tamaño del mundo en metros
        self.dt = 0.1  # Paso de tiempo (segundos)
        self.max_steps = 500
        
        # Parámetros de estacionamiento
        self.parking_tolerance_pos = 0.3  # Tolerancia en posición (m)
        self.parking_tolerance_angle = 0.1  # Tolerancia en ángulo (rad)
        self.parking_max_speed = 0.5  # Velocidad máxima al estacionar (m/s)
        
        # Definir espacios de acción
        if action_type == "continuous":
            # Acciones continuas: [aceleración, giro del volante]
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        else:
            # Acciones discretas: [no hacer nada, avanzar, frenar, girar izq, girar der]
            self.action_space = spaces.Discrete(5)
        
        # Espacio de observación: [x, y, vx, vy, theta, omega, dx, dy, dtheta]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32
        )
        
        # Estado interno
        self.state = None
        self.target_pos = None
        self.target_angle = None
        self.steps = 0
        self.friction = 0.95  # Coeficiente de fricción base
        
        # Para visualización
        self.screen = None
        self.clock = None
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resetea el entorno a un estado inicial aleatorio."""
        super().reset(seed=seed)
        
        # Posición inicial aleatoria (fuera del área objetivo)
        while True:
            x = self.np_random.uniform(-self.world_size/2, self.world_size/2)
            y = self.np_random.uniform(-self.world_size/2, self.world_size/2)
            # Asegurar que no esté muy cerca del objetivo inicialmente
            if abs(x) > 2 or abs(y) > 2:
                break
        
        # Orientación inicial aleatoria
        theta = self.np_random.uniform(0, 2 * np.pi)
        
        # Velocidades iniciales pequeñas
        vx = self.np_random.uniform(-0.5, 0.5)
        vy = self.np_random.uniform(-0.5, 0.5)
        omega = self.np_random.uniform(-0.2, 0.2)
        
        # Posición objetivo (cerca del origen)
        self.target_pos = np.array([0.0, 0.0], dtype=np.float32)
        self.target_angle = 0.0  # Orientación objetivo
        
        # Estado: [x, y, vx, vy, theta, omega]
        self.state = np.array([x, y, vx, vy, theta, omega], dtype=np.float32)
        
        # Fricción variable si está habilitado el ruido
        if self.enable_noise:
            self.friction = 0.95 + self.np_random.uniform(
                -self.friction_variation, self.friction_variation
            )
            self.friction = np.clip(self.friction, 0.8, 1.0)
        
        self.steps = 0
        
        observation = self._get_observation()
        info = {}
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Ejecuta un paso del entorno."""
        # Convertir acción a aceleración y giro
        if self.action_type == "continuous":
            acceleration_action = action[0]
            steering_action = action[1]
        else:
            # Mapear acciones discretas
            if action == 0:  # No hacer nada
                acceleration_action = 0.0
                steering_action = 0.0
            elif action == 1:  # Avanzar
                acceleration_action = 1.0
                steering_action = 0.0
            elif action == 2:  # Frenar
                acceleration_action = -1.0
                steering_action = 0.0
            elif action == 3:  # Girar izquierda
                acceleration_action = 0.0
                steering_action = -1.0
            else:  # Girar derecha
                acceleration_action = 0.0
                steering_action = 1.0
        
        # Aplicar acciones
        acceleration = acceleration_action * self.max_acceleration
        steering = steering_action * self.max_steering
        
        # Actualizar estado físico
        x, y, vx, vy, theta, omega = self.state
        
        # Aplicar aceleración en la dirección del vehículo
        forward_acc = acceleration * np.cos(theta)
        lateral_acc = acceleration * np.sin(theta)
        
        # Actualizar velocidades
        vx += forward_acc * self.dt
        vy += lateral_acc * self.dt
        
        # Aplicar giro (el giro afecta la velocidad angular)
        omega += steering * self.dt
        omega = np.clip(omega, -self.max_angular_velocity, self.max_angular_velocity)
        
        # Aplicar fricción
        vx *= self.friction
        vy *= self.friction
        omega *= self.friction
        
        # Limitar velocidad máxima
        speed = np.sqrt(vx**2 + vy**2)
        if speed > self.max_speed:
            vx = vx * self.max_speed / speed
            vy = vy * self.max_speed / speed
        
        # Aplicar viento lateral si está habilitado
        if self.enable_noise:
            wind_force = self.np_random.normal(0, self.wind_strength)
            vx += wind_force * self.dt
        
        # Actualizar posición y orientación
        x += vx * self.dt
        y += vy * self.dt
        theta += omega * self.dt
        theta = theta % (2 * np.pi)  # Normalizar ángulo
        
        # Actualizar estado
        self.state = np.array([x, y, vx, vy, theta, omega], dtype=np.float32)
        
        # Calcular recompensa
        reward = self._compute_reward()
        
        # Verificar condiciones de término
        terminated = self._is_terminated()
        truncated = self.steps >= self.max_steps
        
        self.steps += 1
        
        observation = self._get_observation()
        info = {
            "distance_to_target": np.sqrt((x - self.target_pos[0])**2 + (y - self.target_pos[1])**2),
            "angle_error": self._normalize_angle(theta - self.target_angle),
            "speed": speed,
            "parked": terminated,
        }
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Construye el vector de observación."""
        x, y, vx, vy, theta, omega = self.state
        
        # Distancia al objetivo
        dx = self.target_pos[0] - x
        dy = self.target_pos[1] - y
        
        # Diferencia angular normalizada
        dtheta = self._normalize_angle(self.target_angle - theta)
        
        # Aplicar ruido a las observaciones si está habilitado
        if self.enable_noise and self.sensor_noise > 0:
            noise_scale = self.sensor_noise
            x += self.np_random.normal(0, noise_scale)
            y += self.np_random.normal(0, noise_scale)
            vx += self.np_random.normal(0, noise_scale * 0.5)
            vy += self.np_random.normal(0, noise_scale * 0.5)
            theta += self.np_random.normal(0, noise_scale * 0.1)
            omega += self.np_random.normal(0, noise_scale * 0.1)
            dx += self.np_random.normal(0, noise_scale)
            dy += self.np_random.normal(0, noise_scale)
            dtheta += self.np_random.normal(0, noise_scale * 0.1)
        
        # Vector de observación: [x, y, vx, vy, theta, omega, dx, dy, dtheta]
        observation = np.array([
            x, y,
            vx, vy,
            theta, omega,
            dx, dy,
            dtheta
        ], dtype=np.float32)
        
        return observation
    
    def _compute_reward(self) -> float:
        """
        Calcula la recompensa usando reward shaping.
        
        La recompensa considera:
        - Distancia al objetivo
        - Error angular
        - Velocidad excesiva al final
        - Penalización por salir del área
        - Gran recompensa por estacionarse correctamente
        """
        x, y, vx, vy, theta, omega = self.state
        
        # Distancia al objetivo
        distance = np.sqrt((x - self.target_pos[0])**2 + (y - self.target_pos[1])**2)
        
        # Error angular
        angle_error = abs(self._normalize_angle(theta - self.target_angle))
        
        # Velocidad
        speed = np.sqrt(vx**2 + vy**2)
        
        # Recompensa base: penalización por distancia
        reward = -distance * 0.5
        
        # Penalización por error angular
        reward -= angle_error * 2.0
        
        # Penalización por velocidad (más importante cerca del objetivo)
        if distance < 2.0:
            reward -= speed * 1.0
        
        # Penalización por salir del área permitida
        if abs(x) > self.world_size/2 or abs(y) > self.world_size/2:
            reward -= 10.0
        
        # Recompensa por estar cerca del objetivo
        if distance < self.parking_tolerance_pos:
            reward += 5.0
            
            # Recompensa adicional por orientación correcta
            if angle_error < self.parking_tolerance_angle:
                reward += 5.0
                
                # Recompensa máxima por estacionarse correctamente
                if speed < self.parking_max_speed:
                    reward += 50.0
        
        # Penalización pequeña por usar acciones (fomenta eficiencia)
        reward -= 0.01
        
        return reward
    
    def _is_terminated(self) -> bool:
        """Verifica si el episodio debe terminar."""
        x, y, vx, vy, theta, omega = self.state
        
        # Distancia al objetivo
        distance = np.sqrt((x - self.target_pos[0])**2 + (y - self.target_pos[1])**2)
        
        # Error angular
        angle_error = abs(self._normalize_angle(theta - self.target_angle))
        
        # Velocidad
        speed = np.sqrt(vx**2 + vy**2)
        
        # Condición de éxito: cerca del objetivo + ángulo correcto + baja velocidad
        if (distance < self.parking_tolerance_pos and
            angle_error < self.parking_tolerance_angle and
            speed < self.parking_max_speed):
            return True
        
        # Condición de fallo: salir del área
        if abs(x) > self.world_size/2 or abs(y) > self.world_size/2:
            return True
        
        return False
    
    def _normalize_angle(self, angle: float) -> float:
        """Normaliza un ángulo al rango [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def render(self):
        """Renderiza el entorno (implementación básica)."""
        if self.render_mode == "human":
            try:
                import pygame
                
                if self.screen is None:
                    pygame.init()
                    self.screen = pygame.display.set_mode((800, 800))
                    pygame.display.set_caption("Parking Environment")
                    self.clock = pygame.time.Clock()
                
                self.screen.fill((255, 255, 255))
                
                # Escalar coordenadas para visualización
                scale = 20  # píxeles por metro
                center_x, center_y = 400, 400
                
                # Dibujar área objetivo (rectángulo verde)
                target_size = 1.0
                target_rect = pygame.Rect(
                    center_x + (self.target_pos[0] - target_size/2) * scale,
                    center_y - (self.target_pos[1] + target_size/2) * scale,
                    target_size * scale,
                    target_size * scale
                )
                pygame.draw.rect(self.screen, (0, 255, 0), target_rect, 2)
                
                # Dibujar vehículo
                x, y, vx, vy, theta, omega = self.state
                car_x = center_x + x * scale
                car_y = center_y - y * scale  # Invertir Y para coordenadas de pantalla
                
                # Dibujar cuerpo del auto (rectángulo rotado)
                car_length = 1.0 * scale
                car_width = 0.5 * scale
                
                # Calcular esquinas del rectángulo rotado
                cos_t = np.cos(theta)
                sin_t = np.sin(theta)
                
                corners = [
                    (-car_length/2, -car_width/2),
                    (car_length/2, -car_width/2),
                    (car_length/2, car_width/2),
                    (-car_length/2, car_width/2),
                ]
                
                rotated_corners = []
                for cx, cy in corners:
                    rx = cx * cos_t - cy * sin_t
                    ry = cx * sin_t + cy * cos_t
                    rotated_corners.append((car_x + rx, car_y - ry))
                
                pygame.draw.polygon(self.screen, (0, 0, 255), rotated_corners)
                
                # Dibujar dirección del auto (línea roja)
                front_x = car_x + car_length/2 * cos_t
                front_y = car_y - car_length/2 * sin_t
                pygame.draw.line(self.screen, (255, 0, 0), (car_x, car_y), (front_x, front_y), 3)
                
                # Dibujar límites del mundo
                world_size_px = self.world_size * scale
                border_rect = pygame.Rect(
                    center_x - world_size_px/2,
                    center_y - world_size_px/2,
                    world_size_px,
                    world_size_px
                )
                pygame.draw.rect(self.screen, (0, 0, 0), border_rect, 2)
                
                pygame.display.flip()
                self.clock.tick(self.metadata["render_fps"])
                
            except ImportError:
                print("Pygame no está instalado. No se puede renderizar.")
        elif self.render_mode == "rgb_array":
            # Implementación básica para rgb_array
            # En una implementación completa, se generaría una imagen numpy
            pass
    
    def close(self):
        """Cierra el entorno y libera recursos."""
        if self.screen is not None:
            import pygame
            pygame.quit()
            self.screen = None
            self.clock = None

