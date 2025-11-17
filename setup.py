"""Setup script for Taiwanese Poker Solver."""

from setuptools import setup, find_packages

setup(
    name="taiwanese_poker_solver",
    version="0.1.0",
    description="Double-board Taiwanese poker solver with simulation training",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
    ],
    python_requires=">=3.8",
)