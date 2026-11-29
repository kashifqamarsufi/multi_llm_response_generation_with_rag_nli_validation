"""
Run XGBoost Training
"""

from train_xgboost import XGBoostTrainer


def main():

    trainer = XGBoostTrainer()

    trainer.train()


if __name__ == "__main__":

    main()