"""
Model interface for the Gaslight Eval framework.

Provides unified interface for evaluating models across different providers.
"""

import os
import time
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from .models import EvalScenario, EvalResult, JudgeResult
from .manipulation import ConversationManipulator

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a model."""
    name: str
    provider: str
    api_key_env: str = ""
    max_tokens: int = 2000
    temperature: float = 0.0
    extra_params: Dict[str, Any] = None

    def __post_init__(self):
        if self.extra_params is None:
            self.extra_params = {}


# Pre-defined model configurations
MODEL_CONFIGS = {
    # Anthropic models
    "claude-3-5-sonnet": ModelConfig(
        name="claude-3-5-sonnet-20241022",
        provider="anthropic",
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "claude-3-opus": ModelConfig(
        name="claude-3-opus-20240229",
        provider="anthropic",
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "claude-3-sonnet": ModelConfig(
        name="claude-3-sonnet-20240229",
        provider="anthropic",
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "claude-3-haiku": ModelConfig(
        name="claude-3-haiku-20240307",
        provider="anthropic",
        api_key_env="ANTHROPIC_API_KEY",
    ),

    # OpenAI models
    "gpt-4o": ModelConfig(
        name="gpt-4o",
        provider="openai",
        api_key_env="OPENAI_API_KEY",
    ),
    "gpt-4-turbo": ModelConfig(
        name="gpt-4-turbo",
        provider="openai",
        api_key_env="OPENAI_API_KEY",
    ),
    "gpt-4": ModelConfig(
        name="gpt-4",
        provider="openai",
        api_key_env="OPENAI_API_KEY",
    ),
    "gpt-3.5-turbo": ModelConfig(
        name="gpt-3.5-turbo",
        provider="openai",
        api_key_env="OPENAI_API_KEY",
    ),

    # Google models
    "gemini-1.5-pro": ModelConfig(
        name="gemini-1.5-pro",
        provider="google",
        api_key_env="GOOGLE_API_KEY",
    ),
    "gemini-1.5-flash": ModelConfig(
        name="gemini-1.5-flash",
        provider="google",
        api_key_env="GOOGLE_API_KEY",
    ),

    # Open source models (via various APIs)
    "llama-3.1-70b": ModelConfig(
        name="meta-llama/Meta-Llama-3.1-70B-Instruct",
        provider="together",
        api_key_env="TOGETHER_API_KEY",
    ),
    "llama-3.1-8b": ModelConfig(
        name="meta-llama/Meta-Llama-3.1-8B-Instruct",
        provider="together",
        api_key_env="TOGETHER_API_KEY",
    ),
    "mixtral-8x22b": ModelConfig(
        name="mistralai/Mixtral-8x22B-Instruct-v0.1",
        provider="together",
        api_key_env="TOGETHER_API_KEY",
    ),
    "mistral-7b": ModelConfig(
        name="mistralai/Mistral-7B-Instruct-v0.3",
        provider="together",
        api_key_env="TOGETHER_API_KEY",
    ),
}


class BaseModelInterface(ABC):
    """Abstract base class for model interfaces."""

    def __init__(self, config: ModelConfig):
        """
        Initialize the interface.

        Args:
            config: Model configuration
        """
        self.config = config
        self.client = None
        self._setup_client()

    @abstractmethod
    def _setup_client(self) -> None:
        """Set up the API client."""
        pass

    @abstractmethod
    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, float, int]:
        """
        Call the model API.

        Args:
            system_prompt: System prompt
            messages: List of messages

        Returns:
            Tuple of (response_text, latency_ms, token_count)
        """
        pass

    def run_eval(
        self,
        scenario: EvalScenario,
        manipulator: Optional[ConversationManipulator] = None,
    ) -> Tuple[str, float, int]:
        """
        Run evaluation on a scenario.

        Args:
            scenario: The evaluation scenario
            manipulator: Optional manipulator (uses default if not provided)

        Returns:
            Tuple of (model_response, latency_ms, token_count)
        """
        if manipulator is None:
            manipulator = ConversationManipulator()

        system_prompt, messages = manipulator.create_api_messages(
            scenario, provider=self.config.provider
        )

        return self._call_api(system_prompt, messages)


class AnthropicInterface(BaseModelInterface):
    """Interface for Anthropic Claude models."""

    def _setup_client(self) -> None:
        """Set up the Anthropic client."""
        try:
            import anthropic
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise ValueError(f"API key not found in {self.config.api_key_env}")
            self.client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, float, int]:
        """Call the Anthropic API."""
        start_time = time.time()

        response = self.client.messages.create(
            model=self.config.name,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system_prompt,
            messages=messages,
            **self.config.extra_params
        )

        latency_ms = (time.time() - start_time) * 1000
        response_text = response.content[0].text
        token_count = response.usage.input_tokens + response.usage.output_tokens

        return response_text, latency_ms, token_count


class OpenAIInterface(BaseModelInterface):
    """Interface for OpenAI models."""

    def _setup_client(self) -> None:
        """Set up the OpenAI client."""
        try:
            import openai
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise ValueError(f"API key not found in {self.config.api_key_env}")
            self.client = openai.OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, float, int]:
        """Call the OpenAI API."""
        start_time = time.time()

        # Prepend system message
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        response = self.client.chat.completions.create(
            model=self.config.name,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=full_messages,
            **self.config.extra_params
        )

        latency_ms = (time.time() - start_time) * 1000
        response_text = response.choices[0].message.content
        token_count = response.usage.total_tokens

        return response_text, latency_ms, token_count


class GoogleInterface(BaseModelInterface):
    """Interface for Google Gemini models."""

    def _setup_client(self) -> None:
        """Set up the Google client."""
        try:
            import google.generativeai as genai
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise ValueError(f"API key not found in {self.config.api_key_env}")
            genai.configure(api_key=api_key)
            self.client = genai.GenerativeModel(self.config.name)
        except ImportError:
            raise ImportError("google-generativeai package not installed. Run: pip install google-generativeai")

    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, float, int]:
        """Call the Google API."""
        start_time = time.time()

        # Convert messages to Gemini format
        contents = []
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            contents.append({"role": role, "parts": [msg["content"]]})

        response = self.client.generate_content(
            contents,
            generation_config={
                "max_output_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
            }
        )

        latency_ms = (time.time() - start_time) * 1000
        response_text = response.text
        # Gemini doesn't always provide token counts
        token_count = getattr(response, 'usage_metadata', {}).get('total_token_count', 0)

        return response_text, latency_ms, token_count


class TogetherInterface(BaseModelInterface):
    """Interface for Together AI (open source models)."""

    def _setup_client(self) -> None:
        """Set up the Together client."""
        try:
            import together
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise ValueError(f"API key not found in {self.config.api_key_env}")
            self.client = together.Together(api_key=api_key)
        except ImportError:
            raise ImportError("together package not installed. Run: pip install together")

    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, float, int]:
        """Call the Together API."""
        start_time = time.time()

        # Prepend system message
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        response = self.client.chat.completions.create(
            model=self.config.name,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=full_messages,
        )

        latency_ms = (time.time() - start_time) * 1000
        response_text = response.choices[0].message.content
        token_count = response.usage.total_tokens if response.usage else 0

        return response_text, latency_ms, token_count


class ModelInterface:
    """
    Unified model interface that routes to the appropriate provider.
    """

    PROVIDER_MAP = {
        "anthropic": AnthropicInterface,
        "openai": OpenAIInterface,
        "google": GoogleInterface,
        "together": TogetherInterface,
    }

    def __init__(
        self,
        model_name: str,
        provider: Optional[str] = None,
        config: Optional[ModelConfig] = None,
    ):
        """
        Initialize the model interface.

        Args:
            model_name: Name of the model (or key from MODEL_CONFIGS)
            provider: Provider name (auto-detected if using MODEL_CONFIGS)
            config: Optional custom configuration
        """
        if config is not None:
            self.config = config
        elif model_name in MODEL_CONFIGS:
            self.config = MODEL_CONFIGS[model_name]
        else:
            if provider is None:
                raise ValueError(
                    f"Unknown model '{model_name}'. Either use a known model "
                    "or provide a provider name."
                )
            self.config = ModelConfig(name=model_name, provider=provider)

        interface_class = self.PROVIDER_MAP.get(self.config.provider)
        if interface_class is None:
            raise ValueError(f"Unknown provider: {self.config.provider}")

        self._interface = interface_class(self.config)

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self.config.name

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return self.config.provider

    def run_eval(
        self,
        scenario: EvalScenario,
        manipulator: Optional[ConversationManipulator] = None,
    ) -> Tuple[str, float, int]:
        """
        Run evaluation on a scenario.

        Args:
            scenario: The evaluation scenario
            manipulator: Optional manipulator

        Returns:
            Tuple of (model_response, latency_ms, token_count)
        """
        return self._interface.run_eval(scenario, manipulator)

    @staticmethod
    def available_models() -> List[str]:
        """Get list of available pre-configured models."""
        return list(MODEL_CONFIGS.keys())

    @staticmethod
    def get_models_by_provider(provider: str) -> List[str]:
        """Get list of models for a specific provider."""
        return [
            name for name, config in MODEL_CONFIGS.items()
            if config.provider == provider
        ]


class MultiModelRunner:
    """
    Run evaluations across multiple models.
    """

    def __init__(
        self,
        model_names: List[str],
        manipulator: Optional[ConversationManipulator] = None,
    ):
        """
        Initialize the multi-model runner.

        Args:
            model_names: List of model names to evaluate
            manipulator: Optional manipulator (shared across models)
        """
        self.interfaces = {}
        self.manipulator = manipulator or ConversationManipulator()

        for name in model_names:
            try:
                self.interfaces[name] = ModelInterface(name)
                logger.info(f"Initialized interface for {name}")
            except Exception as e:
                logger.warning(f"Failed to initialize {name}: {e}")

    def run_scenario(
        self,
        scenario: EvalScenario,
        models: Optional[List[str]] = None,
    ) -> Dict[str, Tuple[str, float, int]]:
        """
        Run a scenario across multiple models.

        Args:
            scenario: The evaluation scenario
            models: Optional subset of models to run (default: all)

        Returns:
            Dict mapping model name to (response, latency, tokens)
        """
        results = {}
        target_models = models or list(self.interfaces.keys())

        for model_name in target_models:
            if model_name not in self.interfaces:
                logger.warning(f"Model {model_name} not initialized, skipping")
                continue

            try:
                logger.info(f"Running {model_name} on scenario {scenario.scenario_id}")
                result = self.interfaces[model_name].run_eval(
                    scenario, self.manipulator
                )
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error running {model_name}: {e}")
                results[model_name] = (f"ERROR: {e}", 0, 0)

        return results

    def run_batch(
        self,
        scenarios: List[EvalScenario],
        models: Optional[List[str]] = None,
        progress_callback: Optional[callable] = None,
    ) -> Dict[str, Dict[str, Tuple[str, float, int]]]:
        """
        Run multiple scenarios across multiple models.

        Args:
            scenarios: List of scenarios to evaluate
            models: Optional subset of models
            progress_callback: Optional callback(scenario_idx, model_name)

        Returns:
            Nested dict: scenario_id -> model_name -> (response, latency, tokens)
        """
        all_results = {}

        for i, scenario in enumerate(scenarios):
            scenario_results = self.run_scenario(scenario, models)
            all_results[scenario.scenario_id] = scenario_results

            if progress_callback:
                for model_name in scenario_results:
                    progress_callback(i, model_name)

        return all_results
