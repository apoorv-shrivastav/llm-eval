"""llm-eval: systematic evaluation of LLM outputs."""

from llm_eval.scorers.base import Scorer, ScorerResult
from llm_eval.runner import Runner, RunResult
from llm_eval.config import SuiteConfig

__version__ = "0.1.0"
__all__ = ["Scorer", "ScorerResult", "Runner", "RunResult", "SuiteConfig"]
