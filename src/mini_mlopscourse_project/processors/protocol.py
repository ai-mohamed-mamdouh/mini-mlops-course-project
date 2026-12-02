from abc import abstractmethod
from typing import Protocol


class PipelineStep(Protocol):

    @abstractmethod
    def run(self, data):
        pass