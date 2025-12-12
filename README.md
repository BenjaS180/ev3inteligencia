# Proyecto: Agente RL para Estacionamiento Autónomo

Implementación de un agente de Aprendizaje por Refuerzo (RL) capaz de estacionar un vehículo en un entorno 2D utilizando Gymnasium y Stable-Baselines3.

## 📋 Archivos del Proyecto

### Archivos Principales (Requeridos)
- `parking_env.py` - Entorno Gymnasium personalizado (ParkingSimple-v0)
- `train_parking.py` - Script principal de entrenamiento
- `evaluate_policy.py` - Script de evaluación y pruebas
- `requirements.txt` - Dependencias del proyecto

### Modelos Entrenados
- `models/sin_ruido/` - Modelo entrenado sin ruido
- `models/con_ruido/` - Modelo entrenado con ruido (BONUS)

### Resultados
- `evaluation_*.png` - Gráficos de evaluación
- `logs/` - Logs de TensorBoard
- `video_estacionamiento.mp4` - Demostración exitosa (agregar)

## 🚀 Instalación

### Requisitos
- Python 3.9 o superior
- pip

### Pasos

1. Crear entorno virtual (recomendado):
```bash
python3 -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

2. Instalar dependencias:
```bash
pip install -r requirements.txt
```

## 🎮 Uso

### 1. Entrenar los Modelos

Entrenar AMBAS configuraciones (requerido por rúbrica):
```bash
python3 train_parking.py --config both --timesteps 150000
```

Entrenar solo una configuración:
```bash
python3 train_parking.py --config sin_ruido --timesteps 150000
python3 train_parking.py --config con_ruido --timesteps 150000
```

**Tiempo estimado:** 30-40 segundos por configuración

### 2. Evaluar los Modelos

Evaluar un modelo específico:
```bash
python3 evaluate_policy.py --model models/sin_ruido/ppo_sin_ruido_final.zip --episodes 50
```

Comparar ambas configuraciones:
```bash
python3 evaluate_policy.py --compare --episodes 50
```

### 3. Ver Resultados en TensorBoard

```bash
tensorboard --logdir ./logs/
```

Luego abre tu navegador en: `http://localhost:6006`

## 🎯 Descripción del Entorno

### Espacio de Observación
Vector de 6 dimensiones:
- `x, y`: Posición del vehículo (normalizada)
- `vx, vy`: Velocidades (normalizadas)
- `dx, dy`: Distancia al objetivo (normalizada)

### Espacio de Acción
Acciones continuas 2D: `[ax, ay]`
- `ax`: Aceleración en X (rango [-1, 1])
- `ay`: Aceleración en Y (rango [-1, 1])

### Función de Recompensa
- **+5.0** por cada metro de reducción de distancia
- **-0.3 * distancia** penalización por estar lejos
- **+100.0** por estacionamiento exitoso
- **-20.0** por salir del área permitida
- Bonos graduales por proximidad al objetivo

### Condición de Éxito
El vehículo debe cumplir:
- Distancia al objetivo < 1.0m
- Velocidad < 1.0 m/s

## 📊 Resultados Esperados

Después del entrenamiento (150k timesteps, ~30-40 segundos):
- **Tasa de éxito:** 35-45%
- **Distancia promedio:** ~1.05m
- **Pasos promedio:** ~120 pasos

## 🔧 Configuraciones Entrenadas

### 1. Sin Ruido (Baseline)
- Entorno determinista
- Hiperparámetros: `learning_rate=2e-4`, `ent_coef=0.005`

### 2. Con Ruido (BONUS +5%)
- Mayor exploración para robustez
- Hiperparámetros: `learning_rate=3e-4`, `ent_coef=0.01`

## 📝 Estructura del Proyecto

```
.
├── parking_env.py          # Entorno Gymnasium
├── train_parking.py        # Entrenamiento
├── evaluate_policy.py      # Evaluación
├── requirements.txt        # Dependencias
├── README.md               # Este archivo
├── models/                 # Modelos entrenados
│   ├── sin_ruido/
│   └── con_ruido/
├── logs/                   # Logs de TensorBoard
│   ├── sin_ruido/
│   └── con_ruido/
└── evaluation_*.png        # Gráficos de evaluación
```

## 🎬 Demostración

Ver archivo: `video_estacionamiento.mp4` (incluir video/GIF)

## 🐛 Solución de Problemas

### Error: "ModuleNotFoundError"
```bash
pip install -r requirements.txt
```

### Pygame no se visualiza (macOS)
Ve a: **Preferencias del Sistema** → **Seguridad** → **Accesibilidad** → Agrega Terminal/Python

### El modelo no mejora
Esto es normal en RL. Una tasa de éxito del 35-45% es un resultado sólido para esta tarea.

## 📚 Documentación Adicional

- **Gymnasium:** https://gymnasium.farama.org/
- **Stable-Baselines3:** https://stable-baselines3.readthedocs.io/
- **PPO Algorithm:** https://arxiv.org/abs/1707.06347

## 🎓 Autores

Proyecto de Aprendizaje por Refuerzo - INACAP

## 📄 Licencia

Este proyecto es con fines educativos.
