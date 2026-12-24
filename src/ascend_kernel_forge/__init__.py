"""AscendKernelForge: Autonomous hardware-in-the-loop Ascend C / Triton kernel evolution engine."""

from .diagnoser import DiagnosticReport, diagnose_failure, diagnose_timeline
from .evolver import EvolutionConfig, EvolutionEngine, EvolutionResult
from .kb import HardwareKB, SRAMCheckResult, check_gemm_tile, check_ub_usage, load_kb
from .verifier import AntiCheatPolicy, VerificationReport, parse_benchmark_log, verify_benchmark_log

__all__ = [
    "AntiCheatPolicy",
    "DiagnosticReport",
    "EvolutionConfig",
    "EvolutionEngine",
    "EvolutionResult",
    "HardwareKB",
    "SRAMCheckResult",
    "VerificationReport",
    "check_gemm_tile",
    "check_ub_usage",
    "diagnose_failure",
    "diagnose_timeline",
    "load_kb",
    "parse_benchmark_log",
    "verify_benchmark_log",
]
