"""Run the paired-flip and brightness E1 training experiment on the shared split.

    uv run python -m E1.template_svm_augmented
"""
from .template_svm import main


if __name__ == "__main__":
    main(augment=True)
