"""Pipeline stages.

Each stage is importable as a module and runnable as ``python -m
meai.stages.<name>``. The orchestrator runs them as separate processes on
purpose: CUDA does not return VRAM to the driver until the owning process
exits, so on a 6 GB card "unload the model" means "kill the process".
"""
