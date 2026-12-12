# Pre-entrega 1: Unified Async LLM Client

Cliente asíncrono en Python que permite usar **OpenAI** o **Anthropic** con el mismo código. Para cambiar de proveedor alcanza con modificar una variable del archivo `.env`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `schemas.py` | Valida los datos con Pydantic: `ChatMessage` y `ModelConfig`. |
| `clients.py` | Clase abstracta `BaseLLMClient` y los clientes `OpenAIClient`, `AnthropicClient` y `MockClient`. |
| `manager.py` | `AsyncLLMManager`: elige el cliente según `LLM_PROVIDER`. |
| `main.py` | Pregunta "¿Qué es la entropía?" en modo normal y en streaming. |
| `.env.example` | Plantilla de las variables de entorno. |

## Cómo ejecutarlo

Requiere Python 3.12. Los comandos son para Windows (PowerShell).

```powershell
# 1. Crear y activar el entorno virtual
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Instalar las dependencias
pip install -r requirements.txt

# 3. Crear el .env a partir de la plantilla y completarlo
Copy-Item .env.example .env

# 4. Ejecutar
python main.py
```

## Variables de entorno

| Variable | ¿Obligatoria? | Descripción |
|---|---|---|
| `LLM_PROVIDER` | Sí | `openai`, `anthropic` o `mock`. |
| `OPENAI_API_KEY` | Solo con `openai` | Clave de OpenAI. |
| `ANTHROPIC_API_KEY` | Solo con `anthropic` | Clave de Anthropic. |
| `OPENAI_MODEL` | No | Por defecto, `gpt-6-luna`. |
| `ANTHROPIC_MODEL` | No | Por defecto, `claude-haiku-5-5`. |

El modo `mock` devuelve una respuesta simulada: sirve para probar el programa sin clave, sin internet y sin costo.

## Manejo de errores

Si la clave es inválida, se alcanza el límite de uso o falla la red, el programa no se corta: muestra un mensaje como `[Error controlado - OpenAI] ...`. Los errores de red y de límite de uso se reintentan hasta 2 veces antes de mostrar el mensaje.

## Nota sobre `temperature`

`ModelConfig` valida `temperature` entre 0 y 2 para los dos proveedores, pero solo se envía a OpenAI. La versión actual de la API de Anthropic ya no acepta ese parámetro y responde con un error 400.

En OpenAI se envía junto con `reasoning_effort="none"`, porque los modelos GPT-6 solo aceptan `temperature` con el razonamiento apagado. Si cambiás `OPENAI_MODEL`, elegí un modelo que admita esa opción.
