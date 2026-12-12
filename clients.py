"""Clientes asíncronos de LLM: todos comparten la interfaz BaseLLMClient."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

import anthropic
import httpx2  # librería de red que usan por dentro los SDK de OpenAI y Anthropic
import openai

from schemas import ChatMessage, ModelConfig


def mensaje_de_error(proveedor: str, sdk, error: Exception) -> str:
    """Convierte una excepción en un texto claro.

    `sdk` es el módulo `openai` o `anthropic`: los dos usan los mismos nombres
    para sus errores. Se pregunta del más específico al más general.
    """
    if isinstance(error, sdk.AuthenticationError):
        detalle = "la API key es inválida o venció. Revisá el archivo .env."
    elif isinstance(error, sdk.RateLimitError):
        detalle = "se alcanzó el límite de uso o no queda saldo. Probá más tarde."
    elif isinstance(error, sdk.NotFoundError):
        detalle = "el modelo no existe o tu cuenta no tiene acceso."
    elif isinstance(error, sdk.APITimeoutError):
        detalle = "la respuesta tardó demasiado."
    elif isinstance(error, (sdk.APIConnectionError, httpx2.HTTPError)):
        detalle = "falló la conexión. Revisá tu internet."
    elif isinstance(error, sdk.APIStatusError):
        detalle = f"la API respondió con el código {error.status_code}."
    else:
        detalle = f"error inesperado de la API ({type(error).__name__})."
    return f"[Error controlado - {proveedor}] {detalle}"


class BaseLLMClient(ABC):
    """Lo que todo proveedor tiene que saber hacer."""

    @abstractmethod
    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        """Devuelve la respuesta completa."""

    @abstractmethod
    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Devuelve la respuesta en fragmentos, a medida que llegan."""
        yield ""  # el yield convierte al método en un generador asíncrono

    async def close(self) -> None:
        """Cierra las conexiones abiertas (si el cliente las tiene)."""


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        # max_retries: el SDK reintenta solo los errores de red y de rate limit.
        self.client = openai.AsyncOpenAI(api_key=api_key, max_retries=2, timeout=60)
        self.model = model

    def _parametros(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        return {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": config.temperature,
            # Los modelos GPT-6 solo aceptan temperature con el razonamiento apagado.
            "reasoning_effort": "none",
            "max_completion_tokens": config.max_tokens,
        }

    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        try:
            respuesta = await self.client.chat.completions.create(
                **self._parametros(messages, config)
            )
            return respuesta.choices[0].message.content or "[Respuesta vacía]"
        except (openai.OpenAIError, httpx2.HTTPError) as error:
            return mensaje_de_error("OpenAI", openai, error)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            respuesta = await self.client.chat.completions.create(
                **self._parametros(messages, config), stream=True
            )
            async for parte in respuesta:
                # Algunas partes traen solo metadatos, sin texto.
                if parte.choices and parte.choices[0].delta.content:
                    yield parte.choices[0].delta.content
        except (openai.OpenAIError, httpx2.HTTPError) as error:
            yield mensaje_de_error("OpenAI", openai, error)

    async def close(self) -> None:
        await self.client.close()


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key, max_retries=2, timeout=60
        )
        self.model = model

    def _parametros(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        # La API de Anthropic ya no acepta `temperature` (responde error 400),
        # por eso config.temperature no se envía.
        parametros = {
            "model": self.model,
            "max_tokens": config.max_tokens,
            "messages": [m.model_dump() for m in messages if m.role != "system"],
        }
        # Anthropic recibe las instrucciones de sistema aparte de los mensajes.
        sistema = "\n".join(m.content for m in messages if m.role == "system")
        if sistema:
            parametros["system"] = sistema
        return parametros

    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        try:
            respuesta = await self.client.messages.create(
                **self._parametros(messages, config)
            )
            # La respuesta viene en bloques: nos quedamos con los de texto.
            texto = "".join(b.text for b in respuesta.content if b.type == "text")
            return texto or f"[Respuesta vacía: {respuesta.stop_reason}]"
        except (anthropic.AnthropicError, httpx2.HTTPError) as error:
            return mensaje_de_error("Anthropic", anthropic, error)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        try:
            async with self.client.messages.stream(
                **self._parametros(messages, config)
            ) as respuesta:
                async for texto in respuesta.text_stream:
                    yield texto
        except (anthropic.AnthropicError, httpx2.HTTPError) as error:
            yield mensaje_de_error("Anthropic", anthropic, error)

    async def close(self) -> None:
        await self.client.close()


class MockClient(BaseLLMClient):
    """Cliente simulado: sirve para probar sin internet, sin clave y sin gastar."""

    RESPUESTA = (
        "(Respuesta simulada) La entropía mide el desorden de un sistema: "
        "cuantas más formas posibles tiene de ordenarse, mayor es su entropía."
    )

    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> str:
        await asyncio.sleep(0.5)
        return self.RESPUESTA

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        for palabra in self.RESPUESTA.split(" "):
            await asyncio.sleep(0.05)
            yield palabra + " "
