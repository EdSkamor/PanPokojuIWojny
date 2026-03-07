import logging
import time

import aiohttp

from cmai.models.vram_manager import vram_manager
from cmai.utils.backoff import exponential_backoff

logger = logging.getLogger(
    "ModelRegistry",
)


import instructor
from pydantic import BaseModel


class ModelProvider:
    """Base class for model providers."""

    async def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    async def generate_structured(
        self, prompt: str, response_model: type[BaseModel], **kwargs,
    ) -> BaseModel:
        raise NotImplementedError


class KimiProvider(ModelProvider):
    """Kimi K2.5 Provider (via OpenAI-compatible API)."""

    def __init__(self, api_key: str, base_url: str = "https://api.moonshot.cn/v1") -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.client = instructor.from_openai(
            aiohttp.ClientSession(),  # This is a bit tricky with instructor/aiohttp
            # Instructor usually expects a patchable client like openai.AsyncOpenAI
        )
        # Actually, instructor is easier with OpenAI client. Let's use it properly.
        from openai import AsyncOpenAI

        self.aclient = instructor.from_openai(AsyncOpenAI(api_key=api_key, base_url=base_url))

    @exponential_backoff(retries=3, base_delay=2.0)
    async def generate(self, prompt: str, **kwargs) -> str:
        start_time = time.time()
        logger.info("Generating via Kimi API...")

        response = await self.aclient.chat.completions.create(
            model=kwargs.get("model", "moonshot-v1-8k"),
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.3),
        )
        content = response.choices[0].message.content
        
        total_time = time.time() - start_time
        tokens = len(content.split())
        tps = tokens / total_time
        logger.info("TELEMETRY [Kimi]: TTFT: N/A | TPS: %.2f", tps)
        return content

    @exponential_backoff(retries=3, base_delay=2.0)
    async def generate_structured(
        self, prompt: str, response_model: type[BaseModel], **kwargs,
    ) -> BaseModel:
        logger.info("Generating structured via Kimi API...")
        return await self.aclient.chat.completions.create(
            model=kwargs.get("model", "moonshot-v1-8k"),
            response_model=response_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 0.1),
            max_retries=kwargs.get("max_retries", 2),
        )


class OllamaProvider(ModelProvider):
    """Local Ollama Provider. Handles sequential VRAM loading."""

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url
        from openai import AsyncOpenAI

        # Ollama is OpenAI-compatible for completions
        self.aclient = instructor.from_openai(
            AsyncOpenAI(base_url=f"{base_url}/v1", api_key="ollama"),
            mode=instructor.Mode.JSON,
        )

    @exponential_backoff(retries=2, base_delay=1.0)
    async def generate(self, prompt: str, **kwargs) -> str:
        start_time = time.time()
        model_id = kwargs.get("model", "qwen2.5")
        logger.info("Generating via Ollama (Model: %s)...", model_id)

        vram_manager.load_model(model_id, lambda: f"Ollama-{model_id}-Loaded")

        response = await self.aclient.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content

        total_time = time.time() - start_time
        tokens = len(content.split())
        tps = tokens / total_time
        logger.info("TELEMETRY [Ollama]: TTFT: N/A | TPS: %.2f", tps)
        return content

    @exponential_backoff(retries=2, base_delay=1.0)
    async def generate_structured(
        self, prompt: str, response_model: type[BaseModel], **kwargs,
    ) -> BaseModel:
        model_id = kwargs.get("model", "qwen2.5")
        logger.info("Generating structured via Ollama (Model: %s)...", model_id)
        vram_manager.load_model(model_id, lambda: f"Ollama-{model_id}-Loaded")

        return await self.aclient.chat.completions.create(
            model=model_id,
            response_model=response_model,
            messages=[{"role": "user", "content": prompt}],
            max_retries=kwargs.get("max_retries", 3),
        )


class ModelRegistry:
    """Unified interface for accessing LLMs. Supports Dual-System Architecture."""

    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {}
        self._stable_model: dict[str, str] | None = {"provider": "ollama", "model": "qwen2.5"}
        self._experimental_model: dict[str, str] | None = {
            "provider": "kimi",
            "model": "moonshot-v1-8k",
        }

    def register_provider(self, name: str, provider: ModelProvider) -> None:
        self._providers[name] = provider

    def set_model_state(self, state: str, provider: str, model: str) -> None:
        """Sets the active model for a given state (STABLE or EXPERIMENTAL)."""
        if state.upper() == "STABLE":
            self._stable_model = {"provider": provider, "model": model}
        elif state.upper() == "EXPERIMENTAL":
            self._experimental_model = {"provider": provider, "model": model}
        else:
            msg = f"Unknown state: {state}"
            raise ValueError(msg)

    def get_model_for_state(self, state: str) -> dict[str, str]:
        if state.upper() == "STABLE" and self._stable_model:
            return self._stable_model
        if self._experimental_model:
            return self._experimental_model
        return {"provider": "ollama", "model": "qwen2.5"}  # Absolute fallback

    async def generate(self, prompt: str, provider_name: str, **kwargs) -> str:
        if provider_name not in self._providers:
            logger.warning("Provider %s not expressly registered. Attempting anyway.", provider_name)
            if provider_name == "ollama":
                self.register_provider("ollama", OllamaProvider())
            elif provider_name == "kimi":
                msg = "Kimi provider requested but not registered with an API key."
                raise ValueError(msg)

        return await self._providers[provider_name].generate(prompt, **kwargs)

    async def generate_from_state(self, prompt: str, state: str = "STABLE", **kwargs) -> str:
        """Generates a response using the model assigned to the given state."""
        model_info = self.get_model_for_state(state)
        merged_kwargs = {**model_info, **kwargs}
        provider = merged_kwargs.pop("provider")
        return await self.generate(prompt, provider, **merged_kwargs)

    async def generate_structured(
        self, prompt: str, response_model: type[BaseModel], state: str = "STABLE", **kwargs,
    ) -> BaseModel:
        """Generates a structured response using Pydantic and instructor."""
        model_info = self.get_model_for_state(state)
        merged_kwargs = {**model_info, **kwargs}
        provider_name = merged_kwargs.pop("provider")

        if provider_name not in self._providers:
            if provider_name == "ollama":
                self.register_provider("ollama", OllamaProvider())
            else:
                msg = f"Provider {provider_name} not registered for structured output."
                raise ValueError(msg)

        return await self._providers[provider_name].generate_structured(
            prompt, response_model, **merged_kwargs,
        )


# Global instances
registry = ModelRegistry()


def initialize_registry(kimi_key: str | None = None) -> None:
    """Initializes the registry with supported providers."""
    if kimi_key:
        registry.register_provider("kimi", KimiProvider(api_key=kimi_key))
    registry.register_provider("ollama", OllamaProvider())
