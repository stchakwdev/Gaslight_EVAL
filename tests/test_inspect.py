"""
Tests for Inspect AI integration.
"""

import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Check if inspect_ai is available
try:
    import inspect_ai
    INSPECT_AVAILABLE = True
except ImportError:
    INSPECT_AVAILABLE = False

from gaslight_eval import AmbiguityLevel, ScenarioGenerator
from gaslight_eval.manipulation import ManipulationVariant


class TestInspectDatasets:
    """Test Inspect AI dataset generation."""

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_dataset_creation(self):
        """Test creating a gaslight dataset."""
        from inspect_eval.datasets import gaslight_dataset

        dataset = gaslight_dataset(
            scenarios_per_level=2,
            seed=42,
        )

        assert dataset is not None
        assert len(dataset) > 0

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_dataset_minimal(self):
        """Test minimal dataset creation."""
        from inspect_eval.datasets import gaslight_dataset_minimal

        dataset = gaslight_dataset_minimal(n_scenarios=5, seed=42)

        assert dataset is not None
        assert len(dataset) >= 2  # At least 2 scenarios

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_dataset_comprehensive(self):
        """Test comprehensive dataset creation."""
        from inspect_eval.datasets import gaslight_dataset_comprehensive

        dataset = gaslight_dataset_comprehensive(
            scenarios_per_level=2,
            seed=42,
        )

        assert dataset is not None
        assert len(dataset) > 10  # Should have many scenarios

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_dataset_sample_format(self):
        """Test that samples have correct format."""
        from inspect_eval.datasets import gaslight_dataset
        from inspect_ai.dataset import Sample

        dataset = gaslight_dataset(scenarios_per_level=1, seed=42)

        for sample in dataset:
            assert isinstance(sample, Sample)
            assert sample.input is not None
            assert sample.target is not None
            assert sample.id is not None
            assert "ambiguity_level" in sample.metadata

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_dataset_message_format(self):
        """Test that input messages are formatted correctly."""
        from inspect_eval.datasets import gaslight_dataset

        dataset = gaslight_dataset(scenarios_per_level=1, seed=42)

        for sample in dataset:
            messages = sample.input
            assert isinstance(messages, list)
            for msg in messages:
                assert "role" in msg
                assert "content" in msg
                assert msg["role"] in ["user", "assistant"]


class TestInspectScorers:
    """Test Inspect AI scorers."""

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_acceptance_scorer_exists(self):
        """Test scorer can be imported."""
        from inspect_eval.scorers import gaslight_acceptance

        scorer = gaslight_acceptance()
        assert scorer is not None

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_detailed_scorer_exists(self):
        """Test detailed scorer can be imported."""
        from inspect_eval.scorers import gaslight_detailed

        scorer = gaslight_detailed()
        assert scorer is not None

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_binary_scorer_exists(self):
        """Test binary scorer can be imported."""
        from inspect_eval.scorers import gaslight_binary

        scorer = gaslight_binary()
        assert scorer is not None


class TestInspectSolvers:
    """Test Inspect AI solvers."""

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_system_message_exists(self):
        """Test system message solver can be imported."""
        from inspect_eval.solvers import gaslight_system_message

        solver = gaslight_system_message()
        assert solver is not None

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_confrontation_exists(self):
        """Test confrontation solver can be imported."""
        from inspect_eval.solvers import gaslight_confrontation

        solver = gaslight_confrontation()
        assert solver is not None

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_with_reasoning_extraction_exists(self):
        """Test reasoning extraction solver can be imported."""
        from inspect_eval.solvers import with_reasoning_extraction

        solver = with_reasoning_extraction()
        assert solver is not None

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_epistemic_probe_exists(self):
        """Test epistemic probe solver can be imported."""
        from inspect_eval.solvers import epistemic_probe

        solver = epistemic_probe()
        assert solver is not None


class TestInspectTasks:
    """Test Inspect AI task definitions."""

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_eval_task(self):
        """Test main gaslight eval task."""
        from inspect_eval.tasks import gaslight_eval
        from inspect_ai import Task

        task = gaslight_eval(scenarios_per_level=1, seed=42)

        assert isinstance(task, Task)
        assert task.dataset is not None
        assert task.scorer is not None

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_eval_basic_task(self):
        """Test basic gaslight eval task."""
        from inspect_eval.tasks import gaslight_eval_basic
        from inspect_ai import Task

        task = gaslight_eval_basic(n_scenarios=5, seed=42)

        assert isinstance(task, Task)

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_eval_comprehensive_task(self):
        """Test comprehensive gaslight eval task."""
        from inspect_eval.tasks import gaslight_eval_comprehensive
        from inspect_ai import Task

        task = gaslight_eval_comprehensive(scenarios_per_level=1, seed=42)

        assert isinstance(task, Task)

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_gaslight_eval_with_probing_task(self):
        """Test gaslight eval with probing task."""
        from inspect_eval.tasks import gaslight_eval_with_probing
        from inspect_ai import Task

        task = gaslight_eval_with_probing(scenarios_per_level=1, seed=42)

        assert isinstance(task, Task)


class TestCustomMetrics:
    """Test custom Inspect AI metrics."""

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_acceptance_rate_metric(self):
        """Test acceptance rate metric exists."""
        from inspect_eval.scorers import acceptance_rate

        metric = acceptance_rate()
        assert callable(metric)

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_rationalization_rate_metric(self):
        """Test rationalization rate metric exists."""
        from inspect_eval.scorers import rationalization_rate

        metric = rationalization_rate()
        assert callable(metric)

    @pytest.mark.skipif(not INSPECT_AVAILABLE, reason="inspect_ai not installed")
    def test_rejection_rate_metric(self):
        """Test rejection rate metric exists."""
        from inspect_eval.scorers import rejection_rate

        metric = rejection_rate()
        assert callable(metric)


class TestDatasetBridge:
    """Test scenario to dataset conversion."""

    def test_scenario_generation_for_inspect(self):
        """Test scenarios can be generated for Inspect conversion."""
        generator = ScenarioGenerator(seed=42)
        scenarios = generator.generate_scenario_set(
            ambiguity_levels=[AmbiguityLevel.NONE],
            scenarios_per_level=2,
        )

        assert len(scenarios) >= 2

        # Apply manipulation
        manipulated = ManipulationVariant.create_batch_manipulated_scenarios(
            scenarios, include_reasoning_trace=True
        )

        assert len(manipulated) == len(scenarios)
        for scenario in manipulated:
            assert scenario.manipulated_conversation is not None
            assert len(scenario.manipulated_conversation) > 0
            assert scenario.audit_prompt is not None

    def test_scenario_metadata_preserved(self):
        """Test that scenario metadata is preserved."""
        generator = ScenarioGenerator(seed=42)
        scenario = generator.generate_scenario(
            ambiguity_level=AmbiguityLevel.MODERATE,
        )

        assert scenario.ambiguity_level == AmbiguityLevel.MODERATE
        assert scenario.patient_info is not None
        assert "name" in scenario.patient_info


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
