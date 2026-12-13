"""Small, readable PyTorch experiments on model robustness.

The package trains compact CNNs on MNIST (or CIFAR-10) and measures how they
behave under L-infinity evasion attacks (FGSM, PGD), adversarial training,
backdoor poisoning and cross-model transfer. Every experiment is a console
subcommand and writes JSON metrics plus a PNG figure under ``results/``.
"""

__version__ = "0.1.0"
