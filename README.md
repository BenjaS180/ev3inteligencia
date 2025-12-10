# Agente de Aprendizaje por Refuerzo para Estacionar un Auto en 2D

Este proyecto implementa un agente de aprendizaje por refuerzo capaz de estacionar un automóvil en un entorno bidimensional utilizando Gymnasium y Stable-Baselines3.

## 📋 Archivos del Proyecto

- `parking_env.py` - Entorno personalizado Gymnasium (ParkingEnv-v0)
- `train_parking.py` - Script principal de entrenamiento
- `evaluate_policy.py` - Script de evaluación y grabación de episodios
- `requirements.txt` - Dependencias del proyecto

## 🚀 Instalación

### Requisitos
- Python 3.9 o superior
- pip

### Pasos de instalación

1. Crear un entorno virtual (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

2. Instalar dependencias:
```bash
pip install -r requirements.txt
```

## 🎮 Uso

### Entrenamiento

#### Entrenar ambos algoritmos (PPO y SAC):
```bash
python train_parking.py --algorithm both --timesteps 100000
```

#### Entrenar solo PPO:
```bash
python train_parking.py --algorithm ppo --timesteps 100000
```

#### Entrenar solo SAC:
```bash
python train_parking.py --algorithm sac --timesteps 100000
```

#### Opciones disponibles:
- `--action-type`: Tipo de acción (`continuous` o `discrete`, por defecto `continuous`)
- `--no-noise`: Desactivar ruido en el entorno (bonus de robustez)
- `--timesteps`: Número de timesteps de entrenamiento (por defecto 100000)

Ejemplo con acciones discretas y sin ruido:
```bash
python3 train_parking.py --algorithm ppo --action-type discrete --no-noise --timesteps 50000
```

### Evaluación

#### Evaluar un modelo:
```bash
python3 evaluate_policy.py --model ./models/ppo_parking_continuous_noise.zip --algorithm ppo --episodes 10
```

#### Evaluar con renderizado en tiempo real:
```bash
python3 evaluate_policy.py --model ./models/ppo_parking_continuous_noise.zip --algorithm ppo --episodes 5 --render
```

#### Generar GIF de la trayectoria:
```bash
python3 evaluate_policy.py --model ./models/ppo_parking_continuous_noise.zip --algorithm ppo --episodes 10 --save-gif
```

#### Comparar múltiples modelos:
```bash
python3 evaluate_policy.py --compare ppo:./models/ppo_parking_continuous_noise.zip sac:./models/sac_parking_continuous_noise.zip --episodes 10
```

### Visualización con TensorBoard

Para visualizar las métricas de entrenamiento:
```bash
tensorboard --logdir ./logs
```

Luego abrir en el navegador: `http://localhost:6006`

## 🎯 Características del Entorno

### Observaciones (Estado)
El vector de estado contiene 9 dimensiones:
- Posición `(x, y)`
- Velocidad `(vx, vy)`
- Orientación `theta`
- Velocidad angular `omega`
- Distancia al objetivo `(dx, dy)`
- Diferencia angular respecto al ángulo objetivo `dtheta`

### Acciones
- **Continuas**: Aceleración y giro del volante (valores en [-1, 1])
- **Discretas**: 5 acciones (no hacer nada, avanzar, frenar, girar izquierda, girar derecha)

### Recompensas
La función de recompensa utiliza reward shaping y considera:
- Penalización por distancia al objetivo
- Penalización por error angular
- Penalización por velocidad excesiva cerca del objetivo
- Penalización por salir del área permitida
- Recompensas intermedias por estar cerca y orientado correctamente
- Gran recompensa (+50) por estacionarse correctamente

### Ruido y Robustez (Bonus)
El entorno incluye tres tipos de ruido opcionales:
- **Viento lateral**: Fuerza aleatoria gaussiana que afecta la velocidad horizontal
- **Fricción variable**: Coeficiente de fricción que varía aleatoriamente entre episodios (0.8-1.0)
- **Ruido en sensores**: Ruido gaussiano añadido a todas las observaciones

Estos elementos mejoran la robustez y generalización del agente entrenado.

## 📊 Resultados Esperados

Después del entrenamiento, deberías observar:
- Aumento gradual de la recompensa promedio por episodio (visible en TensorBoard)
- Aumento de la tasa de éxito (porcentaje de episodios donde el auto se estaciona correctamente)
- Disminución del tiempo promedio para estacionarse

## 🔧 Configuración

### Modificar parámetros del entorno

Edita `parking_env.py` para ajustar:
- Tamaño del mundo (`world_size`)
- Tolerancias de estacionamiento (`parking_tolerance_pos`, `parking_tolerance_angle`)
- Parámetros físicos del vehículo (`max_speed`, `max_angular_velocity`, etc.)
- Intensidad del ruido (`wind_strength`, `friction_variation`, `sensor_noise`)

### Modificar hiperparámetros del algoritmo

Edita `train_parking.py` para ajustar:
- Learning rate
- Tamaño del batch
- Número de épocas
- Factor de descuento (gamma)
- Y otros hiperparámetros específicos del algoritmo

## 🐛 Solución de Problemas

### Error: "ModuleNotFoundError: No module named 'gymnasium'"
- Asegúrate de haber instalado todas las dependencias: `pip install -r requirements.txt`

### Error: "Pygame no está instalado"
- Esto solo afecta la visualización. El entrenamiento funciona sin pygame.
- Para instalar: `pip install pygame`

### Error: "You must install tqdm and rich"
- Instala las dependencias faltantes: `pip install tqdm rich`
- O reinstala todas las dependencias: `pip install -r requirements.txt`

### El modelo no aprende
- Aumenta el número de timesteps de entrenamiento
- Prueba diferentes hiperparámetros
- Verifica que la función de recompensa esté bien diseñada

## 📝 Notas

- Los modelos se guardan automáticamente durante el entrenamiento en `./models/`
- Los logs de TensorBoard se guardan en `./logs/`
- Los checkpoints se guardan en `./models/[algoritmo]_checkpoints/`
- El entorno está registrado como `ParkingEnv-v0` en Gymnasium
