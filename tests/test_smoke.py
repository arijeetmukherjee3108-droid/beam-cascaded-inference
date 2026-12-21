import apache_beam as beam
import pytest
from apache_beam.options.pipeline_options import PipelineOptions
from apache_beam.testing.test_pipeline import TestPipeline
from apache_beam.testing.util import assert_that, equal_to


@pytest.mark.parametrize("runner", ["FnApiRunner", "PrismRunner"])
def test_runner_smoke(runner: str) -> None:
    options = PipelineOptions([f"--runner={runner}"])
    with TestPipeline(options=options) as p:
        output = (
            p
            | "Create" >> beam.Create([1, 2, 3])
            | "Double" >> beam.Map(lambda x: x * 2)
        )
        assert_that(output, equal_to([2, 4, 6]))
