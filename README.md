# 🧠 Llama-3 8B DPO - Human Preference Alignment

> Un modelo de lenguaje ajustado mediante **Direct Preference Optimization (DPO)** para mejorar el razonamiento lógico y la alineación con instrucciones humanas, optimizado para ejecutarse en hardware de consumo (T4 GPU).

## 📊 Métricas de Entrenamiento
El modelo fue entrenado utilizando el dataset `Intel Orca DPO Pairs`, logrando una convergencia estable y una clara separación de preferencias.

| Métrica | Valor Inicial | Valor Final | Interpretación |
| :--- | :--- | :--- | :--- |
| **Training Loss** | 0.693 | **0.654** | Reducción de incertidumbre sin overfitting. |
| **Rewards Margin** | 0.000 | **0.116** | El modelo aprendió a distinguir claramente la respuesta preferida. |
| **Runtime** | - | ~36 min | Entrenamiento eficiente con Unsloth + 4-bit Quantization. |

## 🛠️ Stack Tecnológico
* **Base Model:** Llama-3-8b-Instruct
* **Técnica:** QLoRA (4-bit) + DPO (Direct Preference Optimization)
* **Librería de Optimización:** [Unsloth](https://github.com/unslothai/unsloth) (2x velocidad, -60% memoria)
* **Hardware:** NVIDIA T4 (Google Colab Free Tier)

## 🚀 Uso Rápido
```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    "Benjaxdddd/Llama-3-8b-DPO-Portfolio-V1",
    load_in_4bit = True
)
FastLanguageModel.for_inference(model)

# Tu prompt aquí... (te paso un ejemplo )

prompt_template = """### System:
Eres un asistente de inteligencia artificial experto en lógica y razonamiento. Responde de manera concisa y profesional.

### User:
{pregunta}

### Assistant:
"""

pregunta_usuario = "Explícame por qué Sonic es el mejor juego para autistas."

# Formatear el prompt
input_text = prompt_template.format(pregunta=pregunta_usuario)

# 3. Tokenizar (Convertir texto a números)
inputs = tokenizer([input_text], return_tensors="pt").to("cuda")

# 4. Generar Respuesta (La magia)
print("🤖 Generando respuesta...")
outputs = model.generate(
    **inputs,
    max_new_tokens = 256,   # Longitud máxima de la respuesta
    use_cache = True,       # Acelera la generación
    temperature = 0.7,      # Creatividad (0.0 = Robot, 1.0 = Poeta)
)

# 5. Decodificar (Números a Texto)
respuesta = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

print("\n" + "="*20 + " RESPUESTA DEL MODELO " + "="*20)
# Un pequeño truco de string para mostrar solo lo que dijo el Assistant
print(respuesta.split("### Assistant:\n")[-1])

#Recuerda instalar la libreria para que todo funcione correctamente 