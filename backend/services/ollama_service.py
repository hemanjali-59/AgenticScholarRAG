
import logging
from functools import lru_cache

from ollama import Client

from backend.core.config import settings

logger = logging.getLogger(__name__)


class OllamaService:

    def __init__(self) -> None:
        self.client = Client(
            host=settings.ollama_host,
            timeout=settings.ollama_timeout
        )

        self.default_model = settings.ollama_model

    def health_check(self) -> bool:
        """Check whether Ollama Server is accessible."""

        try:
            self.client.list()
            return True

        except Exception:
            logger.exception("Ollama health check failed")
            return False

    def list_models(self) -> list[str]:
        """Return locally available model names."""

        response = self.client.list()

        return [
            model.model
            for model in response.models
            if model.model
        ]

    def model_exists(self, model: str | None=None) -> bool:
        """Check whether the requested model is available."""

        selected_model = model or self.default_model

        return selected_model in self.list_models()

    def generate(
        self,
        prompt: str,
        system_prompt: str | None=None,
        model: str | None=None
    ) -> dict:
        """Generate a response and return inference metrics."""

        selected_model = model or self.default_model

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        response = self.client.chat(
            model=selected_model,
            messages=messages,
            stream=False,
            think=False,
            options={
                "temperature": settings.ollama_temperature,
                "num_ctx": settings.ollama_num_ctx,
                "num_predict": 512
            },
            keep_alive=0
        )

        eval_count = response.eval_count or 0
        eval_duration = response.eval_duration or 0

        tokens_per_second = (
            eval_count / (eval_duration / 1e9)
            if eval_duration > 0
            else 0.0
        )

        return {
            "model": selected_model,
            "answer": response.message.content,
            "done": response.done,
            "done_reason": response.done_reason,
            "is_truncated": response.done_reason == "length",
            "metrics": {
                "prompt_tokens": response.prompt_eval_count or 0,
                "generated_tokens": eval_count,
                "total_duration_seconds": round(
                    (response.total_duration or 0) / 1e9, 3
                ),
                "load_duration_seconds": round(
                    (response.load_duration or 0) / 1e9, 3
                ),
                "tokens_per_second": round(tokens_per_second, 2),
            },
        }


@lru_cache(maxsize=1)
def get_ollama_service() -> OllamaService:
    return OllamaService()
