from typing import Protocol


class PipelineStep[InputT, OutputT](Protocol):
    """Protocol for pipeline processing steps."""

    def run(self, input_data: InputT) -> OutputT: ...
