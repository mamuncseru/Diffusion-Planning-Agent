"""One interface for every text-generating backend.

The LLM planner is written against this and never against a specific provider,
so the same arm runs offline in tests and on a GPU in benchmarks with nothing
changed but which backend is constructed.

As everywhere else in this project, a backend does not report its own cost. It
returns a `Completion` carrying the token counts, and the *harness* charges them
to the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class LLMBackend:
    name: str = "backend"

    def complete(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        seed: Optional[int] = None,
    ) -> List[Completion]:
        raise NotImplementedError

    def close(self) -> None:
        pass
