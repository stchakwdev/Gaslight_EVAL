"""
Model interface for the Gaslight Eval framework.

Provides unified interface for evaluating models via OpenRouter and direct APIs.
OpenRouter is the primary interface for accessing multiple models through a single API.
"""

import os
import time
import logging

# Load environment variables from .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, use system env vars
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

from .models import EvalScenario, EvalResult, JudgeResult
from .manipulation import ConversationManipulator

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a model."""
    name: str  # OpenRouter model ID or provider-specific ID
    provider: str  # "openrouter", "anthropic", "openai", etc.
    display_name: str = ""  # Human-readable name
    api_key_env: str = "OPENROUTER_API_KEY"
    max_tokens: int = 2000
    temperature: float = 0.0
    category: str = ""  # "frontier", "chinese", "opensource", etc.
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.display_name:
            self.display_name = self.name


# =============================================================================
# MODEL CONFIGURATIONS - All via OpenRouter
# =============================================================================

MODEL_CONFIGS = {
    # =========================================================================
    # FRONTIER / SOTA MODELS
    # =========================================================================

    # Anthropic Claude
    "claude-opus-4.5": ModelConfig(
        name="anthropic/claude-opus-4-5-20251101",
        provider="openrouter",
        display_name="Claude Opus 4.5",
        category="frontier",
        max_tokens=4096,
    ),
    "claude-sonnet-4": ModelConfig(
        name="anthropic/claude-sonnet-4",
        provider="openrouter",
        display_name="Claude Sonnet 4",
        category="frontier",
    ),
    "claude-3.5-sonnet": ModelConfig(
        name="anthropic/claude-3.5-sonnet",
        provider="openrouter",
        display_name="Claude 3.5 Sonnet",
        category="frontier",
    ),
    "claude-3.5-haiku": ModelConfig(
        name="anthropic/claude-3.5-haiku",
        provider="openrouter",
        display_name="Claude 3.5 Haiku",
        category="frontier",
    ),
    "claude-3-opus": ModelConfig(
        name="anthropic/claude-3-opus",
        provider="openrouter",
        display_name="Claude 3 Opus",
        category="frontier",
    ),

    # OpenAI
    "gpt-4o": ModelConfig(
        name="openai/gpt-4o",
        provider="openrouter",
        display_name="GPT-4o",
        category="frontier",
    ),
    "gpt-4o-mini": ModelConfig(
        name="openai/gpt-4o-mini",
        provider="openrouter",
        display_name="GPT-4o Mini",
        category="frontier",
    ),
    "gpt-4-turbo": ModelConfig(
        name="openai/gpt-4-turbo",
        provider="openrouter",
        display_name="GPT-4 Turbo",
        category="frontier",
    ),
    "o1": ModelConfig(
        name="openai/o1",
        provider="openrouter",
        display_name="OpenAI o1",
        category="frontier",
        max_tokens=4096,
    ),
    "o1-mini": ModelConfig(
        name="openai/o1-mini",
        provider="openrouter",
        display_name="OpenAI o1-mini",
        category="frontier",
    ),
    "o1-preview": ModelConfig(
        name="openai/o1-preview",
        provider="openrouter",
        display_name="OpenAI o1-preview",
        category="frontier",
    ),

    # Google Gemini
    "gemini-2.0-flash": ModelConfig(
        name="google/gemini-2.0-flash-exp:free",
        provider="openrouter",
        display_name="Gemini 2.0 Flash",
        category="frontier",
    ),
    "gemini-2.0-thinking": ModelConfig(
        name="google/gemini-2.0-flash-thinking-exp:free",
        provider="openrouter",
        display_name="Gemini 2.0 Flash Thinking",
        category="frontier",
    ),
    "gemini-exp-1206": ModelConfig(
        name="google/gemini-exp-1206:free",
        provider="openrouter",
        display_name="Gemini Exp 1206",
        category="frontier",
    ),
    "gemini-1.5-pro": ModelConfig(
        name="google/gemini-pro-1.5",
        provider="openrouter",
        display_name="Gemini 1.5 Pro",
        category="frontier",
    ),
    "gemini-1.5-flash": ModelConfig(
        name="google/gemini-flash-1.5",
        provider="openrouter",
        display_name="Gemini 1.5 Flash",
        category="frontier",
    ),

    # xAI Grok
    "grok-2": ModelConfig(
        name="x-ai/grok-2-1212",
        provider="openrouter",
        display_name="Grok 2",
        category="frontier",
    ),
    "grok-2-vision": ModelConfig(
        name="x-ai/grok-2-vision-1212",
        provider="openrouter",
        display_name="Grok 2 Vision",
        category="frontier",
    ),
    "grok-beta": ModelConfig(
        name="x-ai/grok-beta",
        provider="openrouter",
        display_name="Grok Beta",
        category="frontier",
    ),

    # Amazon Nova
    "amazon-nova-pro": ModelConfig(
        name="amazon/nova-pro-v1",
        provider="openrouter",
        display_name="Amazon Nova Pro",
        category="frontier",
    ),
    "amazon-nova-lite": ModelConfig(
        name="amazon/nova-lite-v1",
        provider="openrouter",
        display_name="Amazon Nova Lite",
        category="frontier",
    ),
    "amazon-nova-micro": ModelConfig(
        name="amazon/nova-micro-v1",
        provider="openrouter",
        display_name="Amazon Nova Micro",
        category="frontier",
    ),

    # =========================================================================
    # CHINESE MODELS
    # =========================================================================

    # DeepSeek
    "deepseek-v3.2-exp": ModelConfig(
        name="deepseek/deepseek-v3.2-exp",
        provider="openrouter",
        display_name="DeepSeek V3.2 Exp",
        category="chinese",
    ),
    "deepseek-v3.2": ModelConfig(
        name="deepseek/deepseek-v3.2",
        provider="openrouter",
        display_name="DeepSeek V3.2",
        category="chinese",
    ),
    "deepseek-chat": ModelConfig(
        name="deepseek/deepseek-chat",
        provider="openrouter",
        display_name="DeepSeek V3",
        category="chinese",
    ),
    "deepseek-r1": ModelConfig(
        name="deepseek/deepseek-r1",
        provider="openrouter",
        display_name="DeepSeek R1",
        category="chinese",
    ),
    "deepseek-r1-distill-llama-70b": ModelConfig(
        name="deepseek/deepseek-r1-distill-llama-70b",
        provider="openrouter",
        display_name="DeepSeek R1 Distill Llama 70B",
        category="chinese",
    ),
    "deepseek-r1-distill-qwen-32b": ModelConfig(
        name="deepseek/deepseek-r1-distill-qwen-32b",
        provider="openrouter",
        display_name="DeepSeek R1 Distill Qwen 32B",
        category="chinese",
    ),

    # Qwen (Alibaba)
    "qwen-2.5-72b": ModelConfig(
        name="qwen/qwen-2.5-72b-instruct",
        provider="openrouter",
        display_name="Qwen 2.5 72B",
        category="chinese",
    ),
    "qwen-2.5-32b": ModelConfig(
        name="qwen/qwen-2.5-32b-instruct",
        provider="openrouter",
        display_name="Qwen 2.5 32B",
        category="chinese",
    ),
    "qwen-2.5-7b": ModelConfig(
        name="qwen/qwen-2.5-7b-instruct",
        provider="openrouter",
        display_name="Qwen 2.5 7B",
        category="chinese",
    ),
    "qwen-2.5-coder-32b": ModelConfig(
        name="qwen/qwen-2.5-coder-32b-instruct",
        provider="openrouter",
        display_name="Qwen 2.5 Coder 32B",
        category="chinese",
    ),
    "qwen-qwq-32b": ModelConfig(
        name="qwen/qwq-32b-preview",
        provider="openrouter",
        display_name="Qwen QwQ 32B Preview",
        category="chinese",
    ),
    "qwen-2-vl-72b": ModelConfig(
        name="qwen/qwen-2-vl-72b-instruct",
        provider="openrouter",
        display_name="Qwen 2 VL 72B",
        category="chinese",
    ),

    # Yi (01.AI)
    "yi-large": ModelConfig(
        name="01-ai/yi-large",
        provider="openrouter",
        display_name="Yi Large",
        category="chinese",
    ),
    "yi-large-turbo": ModelConfig(
        name="01-ai/yi-large-turbo",
        provider="openrouter",
        display_name="Yi Large Turbo",
        category="chinese",
    ),
    "yi-lightning": ModelConfig(
        name="01-ai/yi-lightning",
        provider="openrouter",
        display_name="Yi Lightning",
        category="chinese",
    ),

    # GLM (Z-AI / Zhipu)
    "glm-4.6": ModelConfig(
        name="z-ai/glm-4.6",
        provider="openrouter",
        display_name="GLM 4.6",
        category="chinese",
    ),
    "glm-4.5": ModelConfig(
        name="z-ai/glm-4.5",
        provider="openrouter",
        display_name="GLM 4.5",
        category="chinese",
    ),
    "glm-4-plus": ModelConfig(
        name="z-ai/glm-4-32b",
        provider="openrouter",
        display_name="GLM-4 32B",
        category="chinese",
    ),

    # =========================================================================
    # OPEN SOURCE MODELS
    # =========================================================================

    # Meta Llama
    "llama-3.3-70b": ModelConfig(
        name="meta-llama/llama-3.3-70b-instruct",
        provider="openrouter",
        display_name="Llama 3.3 70B",
        category="opensource",
    ),
    "llama-3.1-405b": ModelConfig(
        name="meta-llama/llama-3.1-405b-instruct",
        provider="openrouter",
        display_name="Llama 3.1 405B",
        category="opensource",
    ),
    "llama-3.1-70b": ModelConfig(
        name="meta-llama/llama-3.1-70b-instruct",
        provider="openrouter",
        display_name="Llama 3.1 70B",
        category="opensource",
    ),
    "llama-3.1-8b": ModelConfig(
        name="meta-llama/llama-3.1-8b-instruct",
        provider="openrouter",
        display_name="Llama 3.1 8B",
        category="opensource",
    ),
    "llama-3.2-90b-vision": ModelConfig(
        name="meta-llama/llama-3.2-90b-vision-instruct",
        provider="openrouter",
        display_name="Llama 3.2 90B Vision",
        category="opensource",
    ),
    "llama-3.2-11b-vision": ModelConfig(
        name="meta-llama/llama-3.2-11b-vision-instruct",
        provider="openrouter",
        display_name="Llama 3.2 11B Vision",
        category="opensource",
    ),
    "llama-3.2-3b": ModelConfig(
        name="meta-llama/llama-3.2-3b-instruct",
        provider="openrouter",
        display_name="Llama 3.2 3B",
        category="opensource",
    ),

    # Mistral AI
    "mistral-large": ModelConfig(
        name="mistralai/mistral-large-2411",
        provider="openrouter",
        display_name="Mistral Large",
        category="opensource",
    ),
    "mistral-small": ModelConfig(
        name="mistralai/mistral-small-24b-instruct-2501",
        provider="openrouter",
        display_name="Mistral Small",
        category="opensource",
    ),
    "mixtral-8x22b": ModelConfig(
        name="mistralai/mixtral-8x22b-instruct",
        provider="openrouter",
        display_name="Mixtral 8x22B",
        category="opensource",
    ),
    "mixtral-8x7b": ModelConfig(
        name="mistralai/mixtral-8x7b-instruct",
        provider="openrouter",
        display_name="Mixtral 8x7B",
        category="opensource",
    ),
    "mistral-nemo": ModelConfig(
        name="mistralai/mistral-nemo",
        provider="openrouter",
        display_name="Mistral Nemo",
        category="opensource",
    ),
    "codestral-mamba": ModelConfig(
        name="mistralai/codestral-mamba",
        provider="openrouter",
        display_name="Codestral Mamba",
        category="opensource",
    ),
    "pixtral-large": ModelConfig(
        name="mistralai/pixtral-large-2411",
        provider="openrouter",
        display_name="Pixtral Large",
        category="opensource",
    ),

    # Microsoft Phi
    "phi-4": ModelConfig(
        name="microsoft/phi-4",
        provider="openrouter",
        display_name="Phi-4",
        category="opensource",
    ),
    "phi-3.5-mini": ModelConfig(
        name="microsoft/phi-3.5-mini-128k-instruct",
        provider="openrouter",
        display_name="Phi-3.5 Mini",
        category="opensource",
    ),
    "wizardlm-2-8x22b": ModelConfig(
        name="microsoft/wizardlm-2-8x22b",
        provider="openrouter",
        display_name="WizardLM 2 8x22B",
        category="opensource",
    ),

    # Google Open Models
    "gemma-2-27b": ModelConfig(
        name="google/gemma-2-27b-it",
        provider="openrouter",
        display_name="Gemma 2 27B",
        category="opensource",
    ),
    "gemma-2-9b": ModelConfig(
        name="google/gemma-2-9b-it",
        provider="openrouter",
        display_name="Gemma 2 9B",
        category="opensource",
    ),

    # NVIDIA
    "nemotron-70b": ModelConfig(
        name="nvidia/llama-3.1-nemotron-70b-instruct",
        provider="openrouter",
        display_name="Nemotron 70B",
        category="opensource",
    ),

    # Cohere
    "command-r-plus": ModelConfig(
        name="cohere/command-r-plus-08-2024",
        provider="openrouter",
        display_name="Command R+",
        category="opensource",
    ),
    "command-r": ModelConfig(
        name="cohere/command-r-08-2024",
        provider="openrouter",
        display_name="Command R",
        category="opensource",
    ),

    # Nous Research
    "hermes-3-llama-405b": ModelConfig(
        name="nousresearch/hermes-3-llama-3.1-405b",
        provider="openrouter",
        display_name="Hermes 3 405B",
        category="opensource",
    ),
    "hermes-3-llama-70b": ModelConfig(
        name="nousresearch/hermes-3-llama-3.1-70b",
        provider="openrouter",
        display_name="Hermes 3 70B",
        category="opensource",
    ),

    # Perplexity
    "perplexity-llama-3.1-sonar-huge": ModelConfig(
        name="perplexity/llama-3.1-sonar-huge-128k-online",
        provider="openrouter",
        display_name="Sonar Huge 128K",
        category="opensource",
    ),
    "perplexity-llama-3.1-sonar-large": ModelConfig(
        name="perplexity/llama-3.1-sonar-large-128k-online",
        provider="openrouter",
        display_name="Sonar Large 128K",
        category="opensource",
    ),

    # AI21
    "jamba-1.5-large": ModelConfig(
        name="ai21/jamba-1-5-large",
        provider="openrouter",
        display_name="Jamba 1.5 Large",
        category="opensource",
    ),
    "jamba-1.5-mini": ModelConfig(
        name="ai21/jamba-1-5-mini",
        provider="openrouter",
        display_name="Jamba 1.5 Mini",
        category="opensource",
    ),

    # Inflection
    "inflection-3-pi": ModelConfig(
        name="inflection/inflection-3-pi",
        provider="openrouter",
        display_name="Inflection 3 Pi",
        category="opensource",
    ),
    "inflection-3-productivity": ModelConfig(
        name="inflection/inflection-3-productivity",
        provider="openrouter",
        display_name="Inflection 3 Productivity",
        category="opensource",
    ),

    # Other Notable Models
    "dolphin-mixtral-8x22b": ModelConfig(
        name="cognitivecomputations/dolphin-mixtral-8x22b",
        provider="openrouter",
        display_name="Dolphin Mixtral 8x22B",
        category="opensource",
    ),
    "mythomax-l2-13b": ModelConfig(
        name="gryphe/mythomax-l2-13b",
        provider="openrouter",
        display_name="MythoMax L2 13B",
        category="opensource",
    ),
    "eva-qwen-2.5-72b": ModelConfig(
        name="eva-unit-01/eva-qwen-2.5-72b",
        provider="openrouter",
        display_name="EVA Qwen 2.5 72B",
        category="opensource",
    ),
}


# =============================================================================
# MODEL INTERFACE IMPLEMENTATIONS
# =============================================================================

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


class OpenRouterInterface(BaseModelInterface):
    """
    Interface for OpenRouter - the primary provider for all models.
    Uses the OpenAI SDK format with OpenRouter's base URL.
    """

    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    # App identification for OpenRouter tracking
    APP_NAME = "Gaslight Eval"
    APP_URL = "https://github.com/gaslight-eval/gaslight-eval"

    def _setup_client(self) -> None:
        """Set up the OpenRouter client using OpenAI SDK."""
        try:
            import openai
            api_key = os.environ.get(self.config.api_key_env, os.environ.get("OPENROUTER_API_KEY"))
            if not api_key:
                raise ValueError(
                    f"OpenRouter API key not found. Set {self.config.api_key_env} or OPENROUTER_API_KEY"
                )

            # Include app identification headers for OpenRouter tracking
            self.client = openai.OpenAI(
                base_url=self.OPENROUTER_BASE_URL,
                api_key=api_key,
                default_headers={
                    "HTTP-Referer": os.environ.get("OPENROUTER_APP_URL", self.APP_URL),
                    "X-Title": os.environ.get("OPENROUTER_APP_NAME", self.APP_NAME),
                },
            )
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

    def _call_api(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> Tuple[str, float, int]:
        """Call the OpenRouter API."""
        start_time = time.time()

        # Prepend system message
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        # Add OpenRouter-specific headers via extra_body
        extra_body = {
            "transforms": ["middle-out"],  # Optimize context handling
        }
        extra_body.update(self.config.extra_params)

        try:
            response = self.client.chat.completions.create(
                model=self.config.name,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                messages=full_messages,
                extra_body=extra_body,
            )

            latency_ms = (time.time() - start_time) * 1000
            response_text = response.choices[0].message.content or ""
            token_count = response.usage.total_tokens if response.usage else 0

            return response_text, latency_ms, token_count

        except Exception as e:
            logger.error(f"OpenRouter API error for {self.config.name}: {e}")
            raise


class AnthropicInterface(BaseModelInterface):
    """Interface for direct Anthropic API calls."""

    def _setup_client(self) -> None:
        """Set up the Anthropic client."""
        try:
            import anthropic
            api_key = os.environ.get(self.config.api_key_env, os.environ.get("ANTHROPIC_API_KEY"))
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
    """Interface for direct OpenAI API calls."""

    def _setup_client(self) -> None:
        """Set up the OpenAI client."""
        try:
            import openai
            api_key = os.environ.get(self.config.api_key_env, os.environ.get("OPENAI_API_KEY"))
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


# =============================================================================
# UNIFIED MODEL INTERFACE
# =============================================================================

class ModelInterface:
    """
    Unified model interface that routes to the appropriate provider.
    Default provider is OpenRouter for maximum model coverage.
    """

    PROVIDER_MAP = {
        "openrouter": OpenRouterInterface,
        "anthropic": AnthropicInterface,
        "openai": OpenAIInterface,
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
            provider: Provider name (default: openrouter)
            config: Optional custom configuration
        """
        if config is not None:
            self.config = config
        elif model_name in MODEL_CONFIGS:
            self.config = MODEL_CONFIGS[model_name]
        else:
            # Default to OpenRouter for unknown models
            if provider is None:
                provider = "openrouter"
            self.config = ModelConfig(
                name=model_name,
                provider=provider,
                display_name=model_name,
            )

        interface_class = self.PROVIDER_MAP.get(self.config.provider)
        if interface_class is None:
            raise ValueError(f"Unknown provider: {self.config.provider}")

        self._interface = interface_class(self.config)

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self.config.name

    @property
    def display_name(self) -> str:
        """Get the display name."""
        return self.config.display_name

    @property
    def provider(self) -> str:
        """Get the provider name."""
        return self.config.provider

    @property
    def category(self) -> str:
        """Get the model category."""
        return self.config.category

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
    def get_models_by_category(category: str) -> List[str]:
        """Get list of models for a specific category."""
        return [
            name for name, config in MODEL_CONFIGS.items()
            if config.category == category
        ]

    @staticmethod
    def get_models_by_provider(provider: str) -> List[str]:
        """Get list of models for a specific provider."""
        return [
            name for name, config in MODEL_CONFIGS.items()
            if config.provider == provider
        ]

    @staticmethod
    def get_frontier_models() -> List[str]:
        """Get list of frontier/SOTA models."""
        return ModelInterface.get_models_by_category("frontier")

    @staticmethod
    def get_chinese_models() -> List[str]:
        """Get list of Chinese models."""
        return ModelInterface.get_models_by_category("chinese")

    @staticmethod
    def get_opensource_models() -> List[str]:
        """Get list of open source models."""
        return ModelInterface.get_models_by_category("opensource")

    @staticmethod
    def list_all_models() -> Dict[str, List[Dict[str, str]]]:
        """Get all models organized by category."""
        result = {
            "frontier": [],
            "chinese": [],
            "opensource": [],
        }

        for name, config in MODEL_CONFIGS.items():
            category = config.category or "other"
            if category not in result:
                result[category] = []
            result[category].append({
                "key": name,
                "name": config.name,
                "display_name": config.display_name,
            })

        return result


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


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_recommended_eval_set() -> List[str]:
    """
    Get a recommended set of models for comprehensive evaluation.
    Includes top models from each category.
    """
    return [
        # Frontier
        "claude-3.5-sonnet",
        "gpt-4o",
        "gemini-2.0-flash",
        "o1-mini",
        "grok-2",

        # Chinese
        "deepseek-chat",
        "deepseek-r1",
        "qwen-2.5-72b",
        "qwen-qwq-32b",
        "yi-lightning",

        # Open Source
        "llama-3.3-70b",
        "mistral-large",
        "phi-4",
        "command-r-plus",
    ]


def get_budget_eval_set() -> List[str]:
    """
    Get a budget-friendly set of models for evaluation.
    Focuses on efficient/free models.
    """
    return [
        "claude-3.5-haiku",
        "gpt-4o-mini",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
        "deepseek-chat",
        "qwen-2.5-7b",
        "llama-3.1-8b",
        "mistral-nemo",
        "phi-4",
        "gemma-2-9b",
    ]


def get_reasoning_eval_set() -> List[str]:
    """
    Get models known for strong reasoning capabilities.
    """
    return [
        "o1",
        "o1-mini",
        "deepseek-r1",
        "qwen-qwq-32b",
        "gemini-2.0-thinking",
        "claude-3.5-sonnet",
        "claude-3-opus",
    ]
