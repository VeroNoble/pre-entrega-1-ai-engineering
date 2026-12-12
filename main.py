"""Prueba el cliente: la misma pregunta en modo normal y en streaming."""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from manager import AsyncLLMManager, ConfigError
from schemas import ChatMessage, ModelConfig


async def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))

    manager = AsyncLLMManager()
    try:
        client = manager.get_client()
    except ConfigError as error:
        print(f"[Error de configuración] {error}")
        return

    messages = [
        ChatMessage(role="system", content="Respondé en español, en pocas oraciones."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(temperature=0.7, max_tokens=4096)

    print(f"Proveedor: {manager.provider}")
    try:
        print("\n--- Modo normal ---")
        print(await client.generate(messages, config))

        print("\n--- Modo streaming ---")
        async for fragmento in client.stream(messages, config):
            print(fragmento, end="", flush=True)
        print()
    finally:
        await client.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # para que Windows muestre bien los acentos
    asyncio.run(main())
