"""Measurements behind the report. Run them from the repository root:

    python -m bench.apple --output apple.json              # time per layer on Apple silicon
    python -m bench.cuda --output cuda.json                # time per launch on CUDA
    python -m bench.decode MODEL PROMPTS --output d.json   # text of a real model, by number of ranks
"""
