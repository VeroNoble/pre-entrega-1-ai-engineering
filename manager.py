"""Elige qué cliente usar según la variable de entorno LLM_PROVIDER."""

import os

from clients import AnthropicClient, BaseLLMClient, MockClient, OpenAIClient


class ConfigError(Exception):
    """Falta un dato en el .env o tiene un valor incorrecto."""


class AsyncLLMManager:
    # proveedor: (clase, variable de la clave, variable del modelo, modelo por defecto)
    PROVEEDORES = {
        "openai": (OpenAIClient, "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-6-luna"),
        "anthropic": (
            AnthropicClient,
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_MODEL",
            "claude-haiku-5-5",
        ),
    }

    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "").strip().lower()

    def get_client(self) -> BaseLLMClient:
        if self.provider == "mock":
            return MockClient()

        if self.provider not in self.PROVEEDORES:
            raise ConfigError("LLM_PROVIDER tiene que ser openai, anthropic o mock.")

        clase, variable_clave, variable_modelo, modelo = self.PROVEEDORES[self.provider]
        api_key = os.getenv(variable_clave, "").strip()
        if not api_key:
            raise ConfigError(f"Falta {variable_clave} en el archivo .env.")

        return clase(api_key=api_key, model=os.getenv(variable_modelo) or modelo)
