from typing import Any, cast

from mini_mlopscourse_project.processors.protocol import PipelineStep


class Pipeline[InputT, OutputT]:
    """Execute a sequence of processing steps."""

    def __init__(self, steps: list[PipelineStep[Any, Any]]):
        self.steps = steps

    def run(self, input_data: InputT) -> OutputT:
        data: Any = input_data

        for step in self.steps:
            data = step.run(data)

        return cast(OutputT, data)
