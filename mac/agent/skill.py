"""The shape every skill has, so the pipeline can add skills without knowing them."""
from typing import Protocol

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import LLMService


class Skill(Protocol):
    name: str

    def instructions(self) -> str: ...  # text for the system prompt; stable across turns

    def tools(self) -> list[FunctionSchema]: ...

    def register(self, llm: LLMService) -> None: ...  # llm.register_function(name, handler) for each tool
