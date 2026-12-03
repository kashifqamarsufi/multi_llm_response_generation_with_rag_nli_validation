"""
Run XGBoost Training
"""

# Support module execution and the historical direct-script entry point.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.train_xgboost import XGBoostTrainer


def main():

    trainer = XGBoostTrainer()

    trainer.train()


if __name__ == "__main__":

    main()