from mlagents.trainers.torch_entities.components.reward_providers.base_reward_provider import (
    BaseRewardProvider,
)
from mlagents.trainers.settings import RewardSignalSettings
import google.generativeai as genai
import numpy as np
from mlagents.trainers.buffer import AgentBuffer, BufferKey
from mlagents.trainers.settings import LLMSettings
from mlagents_envs import logging_util
from mlagents_envs.base_env import BehaviorSpec
from typing import Optional, Dict, List
from mlagents.trainers.trajectory import ObservationKeyPrefix
from mlagents.trainers.stats import StatsReporter


import sys
import time
import json
import random
from pathlib import Path
import torch
from torch import nn

logger = logging_util.get_logger(__name__)
#DATASET_PATH = r"C:\Users\Jesus\ml-agents\ml-agents\mlagents\trainers\torch_entities\components\reward_providers\llm_dataset.jsonl"
#DATASET_PATH = r"C:\Users\Jesus\ml-agents\ml-agents\mlagents\trainers\torch_entities\components\reward_providers\llm_dataset_action.jsonl"
#DATASET_PATH = r"C:\Users\Jesus\ml-agents\ml-agents\mlagents\trainers\torch_entities\components\reward_providers\llm_dataset_action_gemini-3-flash-preview.jsonl"
#DATASET_PATH = r"C:\Users\Jesus\ml-agents\ml-agents\mlagents\trainers\torch_entities\components\reward_providers\llm_dataset_gemini-3-flash-preview-libertad.jsonl"
DATASET_PATH = r"C:\Users\Jesus\ml-agents\ml-agents\mlagents\trainers\torch_entities\components\reward_providers\llm_dataset_gemini-3-flash-preview-reglas.jsonl"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#CHECKPOINT_PATH = r"C:\Users\Jesus\Desktop\mlp\checkpoints\best_model.pt"
CHECKPOINT_PATH = r"C:\Users\Jesus\Desktop\mlp\checkpoints\best_model_NoAction-Final-Libertad.pt"
#CHECKPOINT_PATH = r"/Users/jesusgimenez/Desktop/mlp/checkpoints/best_model.pt"

class LLMRewardProvider(BaseRewardProvider):
    def __init__(self, spec: BehaviorSpec, settings: LLMSettings):
        super().__init__(spec, settings)        
        try:
            logger.info("[LLMRewardSignal] Recompensa basada en LLM iniciada correctamente.")
            class ResidualBlock(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.block = nn.Sequential(
                        nn.Linear(dim, dim),
                        nn.BatchNorm1d(dim),
                        nn.LeakyReLU(0.1),
                        nn.Linear(dim, dim),
                        nn.BatchNorm1d(dim)
                    )
                    self.activation = nn.LeakyReLU(0.1)
                def forward(self, x):
                    return self.activation(x + self.block(x))
                
            class SimpleMLP(nn.Module):
                def __init__(self, input_dim):
                    super().__init__()
                    self.net = nn.Sequential(
                    nn.Linear(input_dim, 256),
                    nn.LeakyReLU(0.1),
                    ResidualBlock(256),
                    nn.Linear(256, 64),
                    nn.LeakyReLU(0.1),
                    nn.Linear(64, 1)
                )
                def forward(self, x):
                    return self.net(x).squeeze(-1)

            #genai.configure(api_key=settings.api_key)
            #self.model = genai.GenerativeModel(settings.model_name)
            self.temperature = settings.temperature
            self.max_tokens = settings.max_tokens
            self.vec_obs_key = (ObservationKeyPrefix.OBSERVATION, 0)
            self.llm_evaluation_chance = settings.llm_evaluation_chance
            self.initial_phase_steps = 500000
            self.initial_phase_chance = 0.001
            self.mid_phase_steps = 2000000
            self.mid_phase_chance = 0.01
            self.final_phase_chance = 0.05
            self.step_counter = 0
            self.buffer_size = 0
            self.next_llm_evaluation_step = self.llm_evaluation_chance
            self.bonus = 0.0
            self.prueba = 0
            self.input_dim = 12
            self.input_dim_action = 18
            self.model = SimpleMLP(self.input_dim).to(DEVICE)
            self.checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
            self.model.load_state_dict(self.checkpoint["model_state_dict"])
            self.model.eval()
            self.stats_reporter = StatsReporter("CustomReward")

            logger.info(f"[LLMRewardSignal] Recompensa basada en LLM ({settings.model_name}) iniciada correctamente.")
        except Exception as e:
            logger.error(f"[LLMRewardSignal] Error crítico al inicializar el modelo de Gemini: {e}")
            raise # Lanza el error para detener el entrenamiento si el modelo no funciona
    '''
    def init_model(self):
        try:
            # Lee la API Key desde una variable de entorno (más seguro)
            api_key = "AIzaSyDa1OdCD8yryYQYS3Xz_8rkrZUdcmd0B3o"
            if not api_key:
                raise ValueError("La variable de entorno GEMINI_API_KEY no está configurada.")
                
            genai.configure(api_key=api_key)
                
            # Inicializa el modelo una sola vez
            self.model = genai.GenerativeModel(self.model_name)
            print(f"✅ Modelo {self.model_name} inicializado correctamente.")
        except Exception as e:
            print(f"❌ Error al inicializar el modelo: {self.model_name}")    
    '''

    def evaluate(self, mini_batch: AgentBuffer) -> np.ndarray:
        # Decidimos si usar el LLM o la recompensa extrínseca como base
        batch_size = len(mini_batch)
        self.step_counter += mini_batch.num_experiences
        self.buffer_size += batch_size
        self.prueba += batch_size

        current_chance = 0.0
        if self.step_counter < self.initial_phase_steps:
            current_chance = self.initial_phase_chance
        elif self.step_counter < self.mid_phase_steps:
            current_chance = self.mid_phase_chance
        else:
            current_chance = self.final_phase_chance
        '''
        if random.random() < self.llm_evaluation_chance:
            print("evaluate llm, step: ", self.step_counter)
            return self.evaluate_with_llm(mini_batch)
        else:
            #print("evaluate extrinsic")
            return self.get_extrinsic_reward(mini_batch)
        '''
        '''
        if self.step_counter >= self.next_llm_evaluation_step:
            logger.info(f"Paso {self.step_counter} / {self.next_llm_evaluation_step}. Activando evaluación por LLM.")
            self.evaluate_with_llm_2(mini_batch)

            # Actualizamos el umbral para la *siguiente* llamada
            self.next_llm_evaluation_step += self.llm_evaluation_chance
        '''
        
        r_extr = self.get_extrinsic_reward(mini_batch)
        #return r_extr
        Phi = self.evaluate_with_nn(mini_batch)
        #print(r_extr)
        #print(Phi)
        

        #print("r_extr: ", r_extr)
        #print("predicted: ", predicted)
        gamma = 0.99
        shaping = np.zeros_like(Phi, dtype=np.float32)
        dones = mini_batch[BufferKey.DONE]
        for i in range(1, len(Phi)):
            if dones[i-1]:
                shaping[i] = 0.0
            else:
                shaping[i] = gamma * Phi[i] - Phi[i-1]
        #alpha = 1.0  # escalar Phi no rompe la propiedad teórica
        #final = r_extr + alpha * shaping

        def alpha_for_fraction(r_extr, shaped, fraction=0.25):  # 25% de la varianza del extrínseco
            vr, vs = np.var(r_extr), np.var(shaped)
            if vs <= 1e-12: return 0.0
            return float(np.sqrt((fraction * vr) / vs))

        alpha = alpha_for_fraction(r_extr, shaping, fraction=0.25)
        final = np.clip(r_extr + alpha * shaping, -1.0, 1.0)
        #print(f"Step {self.step_counter}: r_extr={r_extr[3]}, shaping={shaping[3]}, final={final[3]}")
        self.stats_reporter.add_stat("Rewards/Extrinsic", float(np.mean(r_extr)))
        self.stats_reporter.add_stat("Rewards/Shaping", float(np.mean(shaping)))
        self.stats_reporter.add_stat("Rewards/Final", float(np.mean(final)))


        #sys.exit(0)
        '''
        alpha = 0.2
        shaped = predicted - 0.5
        
        shaped[is_terminal] = 0.0
        
        if self.step_counter >= self.next_llm_evaluation_step:
            # Hemos alcanzado el umbral, llamamos al LLM
            logger.info(f"Paso {self.step_counter} / {self.next_llm_evaluation_step}. Activando evaluación por LLM.")
            
            # Actualizamos el umbral para la *siguiente* llamada
            self.next_llm_evaluation_step += self.llm_evaluation_chance
            
            self.evaluate_with_llm(mini_batch)
            #r_llm = self.evaluate_with_llm(mini_batch)
            #r_llm_scaled = (r_llm - 0.5) * 2.0
            #alpha = 0.1  # Peso del LLM shaping
            
            #result = r_extr + alpha * r_llm_scaled

            #logger.info(f"[DEBUG] r_ll_scaled = {r_llm_scaled},  result = {result}")

            #return result
            
            #logger.info(f"[DEBUG] r_extr mean = {r_extr.mean():.4f},  r_llm mean scaled = {r_llm_scaled.mean():.4f}"
        
        final_reward = r_extr + alpha * shaped
        '''
        #print("final reward: ", final_reward)
        return final

    def evaluate_with_nn(self, mini_batch: AgentBuffer) -> np.ndarray:

        # Extraer las estadísticas de normalización
        X_mean = self.checkpoint["X_mean"]
        X_std = self.checkpoint["X_std"]
        y_mean = self.checkpoint["y_mean"]
        y_std = self.checkpoint["y_std"]

        # Asegurar tensores torch y device coherente
        # Si son numpy/torch mix -> convertir a torch
        if not isinstance(X_mean, torch.Tensor):
            X_mean = torch.tensor(X_mean, dtype=torch.float32)
        if not isinstance(X_std, torch.Tensor):
            X_std = torch.tensor(X_std, dtype=torch.float32)
        # mover al DEVICE
        X_mean = X_mean.to(DEVICE)
        X_std = X_std.to(DEVICE)

        obs = mini_batch[self.vec_obs_key]
        batch_size = len(obs)
        dones = mini_batch[BufferKey.DONE]
        #actions = mini_batch[BufferKey.CONTINUOUS_ACTION]

        rewards = np.full(batch_size, 0.5, dtype=np.float32)

        valid_idxs = []
        X_batch_list = []
        for i in range(1, batch_size):
            if dones[i-1]:
                continue
            prev = obs[i-1]
            #action = actions[i-1]
            cur = obs[i]
            # construir features EXACTAMENTE igual que en entrenamiento!
            prev_metrics = np.array([
                np.linalg.norm(prev[15:18]),
                float(prev[1]), float(prev[2]), float(prev[3]),
                float(prev[0]),
                float(prev[11:15][3])
            ], dtype=np.float32)
            curr_metrics = np.array([
                np.linalg.norm(cur[15:18]),
                float(cur[1]), float(cur[2]), float(cur[3]),
                float(cur[0]),
                float(cur[11:15][3])
            ], dtype=np.float32)
            '''action_metrics = np.array([
                np.linalg.norm(action[15:18]),
                float(action[1]), float(action[2]), float(action[3]),
                float(action[0]),
                float(action[11:15][3])
            ], dtype=np.float32)'''
            delta = curr_metrics - prev_metrics
            #vec = np.concatenate([curr_metrics, delta, action_metrics])
            vec = np.concatenate([curr_metrics, delta])
            X_batch_list.append(vec)
            valid_idxs.append(i)

        # Default: 0.5 para todos
        preds = np.full(batch_size, 0.5, dtype=np.float32)

        if len(X_batch_list) == 0:
            return preds

        # convertir a tensor y normalizar (vectorizado)
        X_batch_tensor = torch.tensor(np.array(X_batch_list), dtype=torch.float32, device=DEVICE)
        X_norm = (X_batch_tensor - X_mean) / X_std

        # inferencia en batch
        self.model.eval()
        with torch.no_grad():
            # desnormalizar
            out_norm = self.model(X_norm) # Salida escalada
            
            # 5. Desnormalización (Volver al rango del score original)
            out_des = (out_norm * y_std) + y_mean
            out_des = out_des.cpu().numpy()

        # rellenar en preds
        for idx, val in zip(valid_idxs, out_des):
            # opcional: clip predicciones a rango plausible (ej. [0,1])
            preds[idx] = np.clip(float(val), 0.0, 1.0)

        return preds

        '''
        for i in range(1, batch_size):
            # Un paso no se puede evaluar si es el primero del batch (i=0) o si el paso anterior fue el final de un episodio (dones[i-1] es True)
            is_first_step = (i == 0) or dones[i - 1]
            
            if not is_first_step:
                # Si llegamos aquí, tenemos una transición válida: (i-1) -> i
                prev_obs_vector = obs[i - 1]
                current_obs_vector = obs[i]

                # --- Extraemos las 6 métricas del ESTADO ANTERIOR ---
                prev_metrics = [
                    np.linalg.norm(prev_obs_vector[15:18]),
                    *prev_obs_vector[1:4],
                    prev_obs_vector[0],
                    prev_obs_vector[11:15][3]
                ]
                
                # --- Extraemos las 6 métricas del ESTADO ACTUAL ---
                curr_metrics = [
                    np.linalg.norm(current_obs_vector[15:18]),
                    *current_obs_vector[1:4],
                    current_obs_vector[0],
                    current_obs_vector[11:15][3]
                ]

                new_sample_data = prev_metrics + curr_metrics

                X_sample_tensor = torch.tensor(new_sample_data, dtype=torch.float32).unsqueeze(0)

                X_sample_normalized = (X_sample_tensor - X_mean) / X_std
                X_sample_normalized = X_sample_normalized.to(DEVICE)

                # --- PASO 7: Realizar la predicción ---
                with torch.no_grad(): # Desactiva el cálculo de gradientes para la inferencia
                    predicted_score_normalized = self.model(X_sample_normalized)

                predicted_score = (predicted_score_normalized.item() * y_std) + y_mean

                rewards[i] = predicted_score
            '''
        return rewards
    
    def evaluate_with_llm(self, mini_batch: AgentBuffer) -> np.ndarray:
        
        #logger.info(f"[LLMRewardSignal] Evaluando batch de tamaño {len(mini_batch)}")
        batch_size = mini_batch.num_experiences
        obs = mini_batch[self.vec_obs_key]  # shape (batch, obs_dim)
        rewards = np.zeros(batch_size, dtype=np.float32)

        prompt_list = []
        for i in range(batch_size):
            current_obs_vector = obs[i]

            #print("current_obs_vector: ", current_obs_vector)
            velocity_error = current_obs_vector[0]
            #print("velocity_error: ", velocity_error)
                
            # Velocidad promedio del agente (índices 1-3)
            agent_velocity = current_obs_vector[1:4]
            #print("agent_velocity: ", agent_velocity)
                
            # Posición del objetivo relativa al agente (índices 15-17)
            target_position_relative = current_obs_vector[15:18]
            #print("target_position_relative: ", target_position_relative)
            distance_to_target = np.linalg.norm(target_position_relative)
            #print("distance_to_target: ", distance_to_target)
                
            # Rotación de la cabeza relativa al objetivo (índices 11-14)
            head_rotation_q = current_obs_vector[11:15] # x, y, z, w
            #print("head_rotation_q: ", head_rotation_q)
            # Un 'w' cercano a 1 significa que está mirando hacia adelante.
            head_alignment = head_rotation_q[3]
            #print("head_alignment: ", head_alignment)

            # --- CREACIÓN DE UN PROMPT SIGNIFICATIVO Y CORTO ---
            prompt_dict = {
                "id": i,
                "distancia_objetivo": f"{distance_to_target:.2f}",
                "velocidad_agente": np.round(agent_velocity, 2).tolist(),
                "error_velocidad": f"{velocity_error:.2f}",
                "alineacion_cabeza": f"{head_alignment:.2f}"
            }
            prompt_list.append(prompt_dict)
        
        prompt_list_json = json.dumps(prompt_list, indent=2)
    
        batch_prompt = (
            "Eres un experto en robótica. A continuación se presenta un lote de estados de un agente humanoide en formato JSON. "
            "Para cada estado, proporciona una recompensa de 0.0 (muy malo) a 1.0 (excelente).\n\n"
            "**IMPORTANTE**: Tu respuesta debe ser ÚNICAMENTE el objeto JSON y nada más. "
            "No incluyas explicaciones, texto introductorio, ni la palabra 'json' o bloques de código (```).\n\n"
            "Ejemplo de respuesta deseada: {\"0\": 0.1, \"1\": 0.8, \"2\": 0.5}\n\n"
            f"Datos de los estados a evaluar:\n{prompt_list_json}"
        )
        

        response = self.model.generate_content(
            batch_prompt,
            generation_config = genai.types.GenerationConfig(
                temperature=self.temperature
            )
        )

        cleaned_response = response.text.strip().replace("```json", "").replace("```", "")
        reward_dict = json.loads(cleaned_response)
        
        for id, reward in reward_dict.items():
            int_id = int(id)

            #rewards[int_id] = np.clip(float(reward), 0.0, 1.0)
            rewards[int_id] = float(reward)
        
        print("rewards: ", rewards)

        #return rewards
        #test_rewards = np.full(shape=batch_size, fill_value=0.5, dtype=np.float32)
        return rewards

    def get_extrinsic_reward(self, mini_batch: AgentBuffer) -> np.ndarray:
        """
        Lee la recompensa extrínseca (calculada en C#) directamente del buffer.
        """
        return np.array(mini_batch[BufferKey.ENVIRONMENT_REWARDS], dtype=np.float32)
    

    def _extract_metrics_for_prompt(self, obs_vector: np.ndarray) -> dict:
        """Extrae métricas clave de un vector de observación y las formatea para el prompt."""
        distance_to_target = np.linalg.norm(obs_vector[15:18])
        agent_velocity = obs_vector[1:4]
        velocity_error = obs_vector[0]
        head_alignment = obs_vector[11:15][3]  # 'w' del cuaternión
        
        return {
            "distancia_objetivo": float(distance_to_target),
            "velocidad_agente": [float(x) for x in agent_velocity.tolist()],
            "error_velocidad": float(velocity_error),
            "alineacion_cabeza": float(head_alignment)
        }
        '''
        return {
            "distancia_objetivo": f"{distance_to_target:.2f}",
            "velocidad_agente": np.round(agent_velocity, 2).tolist(),
            "error_velocidad": f"{velocity_error:.2f}",
            "alineacion_cabeza": f"{head_alignment:.2f}"
        }'''
    
    def save_llm_sample(self, prev_obs, curr_obs, score):
        sample = {
            "prev_metrics": prev_obs.tolist() if hasattr(prev_obs, "tolist") else prev_obs,
            "curr_metrics": curr_obs.tolist() if hasattr(curr_obs, "tolist") else curr_obs,
            #"action":  action_obs.tolist() if hasattr(action_obs, "tolist") else action_obs,
            "score": float(score)
        }

        with open(DATASET_PATH, "a") as f:
            f.write(json.dumps(sample) + "\n")

    def evaluate_with_llm_2(self, mini_batch: AgentBuffer) -> np.ndarray:
        
        batch_size = mini_batch.num_experiences
        obs = mini_batch[self.vec_obs_key]
        # [NUEVO] Obtenemos el flag 'done' para saber dónde terminan los episodios
        dones = mini_batch[BufferKey.DONE]
        #actions = mini_batch[BufferKey.CONTINUOUS_ACTION]
        
        # [NUEVO] Inicializamos las recompensas a 0.5 (neutral) por defecto.
        # Los estados de inicio de episodio se quedarán con esta recompensa.
        rewards = np.full(batch_size, 0.5, dtype=np.float32)

        prompt_list = []
        # [NUEVO] Mapea el índice del prompt al índice original del batch
        prompt_to_batch_idx_map = {} 

        for i in range(batch_size):
            # Solo podemos evaluar una transición si NO es el primer paso de un episodio.
            # El primer paso es i=0 o cuando el estado anterior fue 'done'.
            is_first_step = (i == 0) or dones[i - 1]
            if not is_first_step:
                
                prev_obs_vector = obs[i - 1]
                #action_vector = actions[i - 1]
                current_obs_vector = obs[i]

                # --- [NUEVO] Creación del prompt basado en la transición ---
                prompt_dict = {
                    "id": len(prompt_list), # Usamos un ID secuencial para el JSON
                    "estado_anterior": self._extract_metrics_for_prompt(prev_obs_vector),
                    "estado_actual": self._extract_metrics_for_prompt(current_obs_vector)
                    #"accion": self._extract_metrics_for_prompt(action_vector)
                }
                prompt_list.append(prompt_dict)
                prompt_to_batch_idx_map[len(prompt_list) - 1] = i
        
        #print("promp_list", prompt_list)
        # Si no hay transiciones válidas para evaluar (p. ej., un batch de solo inicios), devolvemos recompensa neutral
        if not prompt_list:
            logger.warning("[LLMRewardSignal] No se encontraron transiciones válidas para evaluar en el batch.")
            return rewards

        prompt_list_json = json.dumps(prompt_list, indent=2)
        # [NUEVO] El prompt ahora pide evaluar la MEJORA, no el estado.

        
        batch_prompt = (
            "Actúa como un sistema de función de recompensa algorítmica para un robot humanoide. "
            "Recibirás un lote de estados en JSON. Tu objetivo es calcular un 'score' escalar (0.0 a 1.0) "
            "basándote estrictamente en las siguientes reglas de prioridad:\n\n"
            
            "1. **Distancia al objetivo (Prioridad ALTA):** Si 'distancia_objetivo' es baja, el score base debe ser alto. "
            "Si es alta, el score debe caer drásticamente.\n"
            "2. **Alineación de la cabeza (Prioridad MEDIA):** Actúa como un multiplicador. Una mala alineación (< 0.5) debería penalizar el score final.\n"
            "3. **Error de velocidad (Prioridad BAJA):** Úsalo para refinar. Menor error sube ligeramente la nota.\n\n"
            
            "Evalúa cada estado mentalmente paso a paso, pero devuelve **SOLAMENTE** el resultado final.\n\n"
            
            "**FORMATO DE SALIDA OBLIGATORIO**:\n"
            "Tu respuesta debe ser estricamente un objeto JSON válido plano. Formato: {\"id\": score}. "
            "Sin bloques de código markdown, sin explicaciones, sin texto extra. Con score de dos decimales."
            "Ejemplo: {\"0\": 0.15, \"1\": 0.95, \"2\": 0.44}\n\n"
            
            f"Datos de entrada:\n{prompt_list_json}"
        )
        
        '''
        batch_prompt_libertad = (
            "Actúa como un diseñador experto de funciones de recompensa (Reward Shaping) para Aprendizaje por Refuerzo. "
            "Tu tarea es evaluar la calidad de las transiciones de un agente humanoide basándote en su estado físico.\n\n"

            "### Contexto de las Variables:\n"
            "- 'distancia_objetivo': Distancia euclidiana al target. (0 es la meta, valores altos son malos).\n"
            "- 'error_velocidad': Diferencia entre la velocidad actual y la deseada. (Bajo es mejor).\n"
            "- 'alineacion_cabeza': Producto escalar (Dot Product) de la mirada hacia el objetivo. (1.0 es perfecto, -1.0 es la dirección opuesta).\n"
            "- 'velocidad_agente': Vector crudo de velocidad [x, y, z] (para contexto de estabilidad).\n\n"

            "### Objetivo del Agente:\n"
            "El agente debe acercarse al objetivo de forma eficiente manteniendo la mirada fija en él.\n\n"

            "### Instrucción:\n"
            "Asigna un 'score' escalar de 0.0 (pésimo estado) a 1.0 (estado ideal) para cada entrada basándote en tu criterio experto global.\n\n"

            "### Formato de Salida:\n"
            "Devuelve **EXCLUSIVAMENTE** un JSON válido con el formato {\"id\": score}. "
            "PROHIBIDO incluir texto, explicaciones, markdown o saltos de línea fuera del JSON.\n\n"
            "Ejemplo: {\"0\": 0.15, \"1\": 0.95, \"2\": 0.44}\n\n"

            f"Datos a evaluar:\n{prompt_list_json}"
        )
        '''
        '''
        batch_prompt = (
            "Eres un experto en robótica. A continuación se presenta un lote de transiciones de estado (anterior -> actual) de un agente humanoide y la acción que se tomo para pasar a ese estado actual. "
            "Para cada transición, evalúa la MEJORA. Una recompensa de 1.0 significa una mejora excelente, 0.5 es un cambio neutral o sin importancia, y 0.0 es un mal movimiento.\n\n"
            "Considera: ¿Se acercó al objetivo? ¿Mejoró su velocidad hacia adelante (eje X)? ¿Mantuvo una buena orientación?\n\n"
            "**IMPORTANTE**: Tu respuesta debe ser ÚNICAMENTE el objeto JSON con las recompensas. No incluyas explicaciones.\n\n"
            "Ejemplo de respuesta deseada: {\"0\": 0.8, \"1\": 0.2, \"2\": 0.5}\n\n"
            f"Datos de las transiciones a evaluar:\n{prompt_list_json}"
        )
        '''
        
        try:
            response = self.model.generate_content(
                batch_prompt,
                generation_config = genai.types.GenerationConfig(
                    temperature=self.temperature
                )
            )
            #print("res: ", response)

            cleaned_response = response.text.strip().replace("```json", "").replace("```", "")
            if not cleaned_response:
                logger.warning("[LLMRewardSignal] La respuesta del LLM estaba vacía.")
                #return rewards

            reward_dict = json.loads(cleaned_response)
            i = 1
            for id_str, reward_val in reward_dict.items():
                prompt_id = int(id_str)
                # [NUEVO] Usamos el mapa para colocar la recompensa en el índice correcto del batch
                if prompt_id in prompt_to_batch_idx_map:
                    batch_idx = prompt_to_batch_idx_map[prompt_id]
                    # [RECOMENDACIÓN] Usamos clip para garantizar que la recompensa esté en el rango esperado (0-1)
                    val = np.clip(float(reward_val), 0.0, 1.0)
                    rewards[batch_idx] = val

                    prev_metrics = prompt_list[prompt_id]["estado_anterior"]
                    curr_metrics = prompt_list[prompt_id]["estado_actual"]
                    #accion_metrics = prompt_list[prompt_id]["accion"]

                    #print(f"prev: {prev_metrics}")
                    #print(f"curr: {curr_metrics}")
                    #print(f"val: {val}")

                    #self.save_llm_sample(prev_metrics, curr_metrics, accion_metrics, val)
                    self.save_llm_sample(prev_metrics, curr_metrics, val)
                    i+=1
            print(f"introducidos: {i}")
            time.sleep(140)        
            
            logger.info(f"[LLMRewardSignal] Recompensas de transición del LLM procesadas. Media: {np.mean(rewards):.4f}")
            #return rewards

        except (json.JSONDecodeError, TypeError, ValueError, KeyError) as e:
            logger.error(f"[LLMRewardSignal] Fallo al procesar la respuesta del LLM. Error: {e}")
            if 'response' in locals() and hasattr(response, 'text'):
                logger.error(f"[LLMRewardSignal] Respuesta recibida: {response.text}")
            #return rewards # En caso de error, devuelve las recompensas neutrales
    

    def update(self, batch: AgentBuffer) -> Dict[str, float]:
        """
        No hay critic ni aprendizaje adicional para esta señal,
        así que simplemente devolvemos un dict vacío.
        """
        #logger.info(f"[PPO] Actualización en paso {self.step_counter} tras llenar buffer de {self.buffer_size}")
        return {}