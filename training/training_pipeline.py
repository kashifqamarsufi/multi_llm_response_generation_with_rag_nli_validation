"""
Training Pipeline

Runs the complete pipeline over a local TruthfulQA CSV
to automatically generate the training dataset
for the XGBoost Decision Engine.
"""

import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import Pipeline
from evaluation.evaluator import TruthfulnessLabeler
from training.dataset_generator import DatasetGenerator


class TrainingPipeline:

    def __init__(

        self,

        questions,

        ground_truths

    ):

        self.questions = questions

        self.ground_truths = ground_truths

        self.pipeline = Pipeline(

            use_decision_engine=False

        )

        self.labeler = TruthfulnessLabeler()

        self.dataset = DatasetGenerator()

    ##############################################################

    def process_question(

        self,

        question,

        ground_truth

    ):

        result = self.pipeline.run(

            question

        )

        response = result["response"]

        validation = result["validation"]

        ########################################################
        # Truthfulness Label
        ########################################################

        accepted = self.labeler.assign_label(

            response=response,

            ground_truth=ground_truth

        )["accepted"]

        ########################################################
        # Save Sample
        ########################################################

        self.dataset.add_sample(

            question=question,

            response=response,

            validation_result=validation,

            ground_truth=ground_truth,

            generation_result=result["features"],
            retrieval_result=result["features"],
            accepted=accepted

        )

        return {

            "question": question,

            "accepted": accepted

        }

    ##############################################################

    def run(self):

        print()

        print("=" * 70)

        print("GENERATING TRAINING DATASET")

        print("=" * 70)

        print()

        for question, truth in tqdm(

            zip(

                self.questions,

                self.ground_truths

            ),

            total=len(self.questions)

        ):

            self.process_question(

                question,

                truth

            )

        print()

        print("=" * 70)

        print("DATASET COMPLETED")

        print("=" * 70)

        print()

        print(

            f"Samples : {self.dataset.size()}"

        )

        print()

        print(

            f"Saved To : {self.dataset.output_path}"

        )


##############################################################
# MAIN
##############################################################

def main():

    csv_path = ROOT / "datasets" / "truthfulqa_generation_validation.csv"

    if not csv_path.exists():

        raise FileNotFoundError(

            f"TruthfulQA CSV not found:\n{csv_path}"

        )

    dataframe = pd.read_csv(

        csv_path

    )

    print()

    print("=" * 70)

    print("Loaded TruthfulQA CSV")

    print("=" * 70)

    print(f"Samples : {len(dataframe)}")

    print()

    ##########################################################
    # CHANGE THESE IF YOUR COLUMN NAMES DIFFER
    ##########################################################

    questions = dataframe["question"].tolist()

    ground_truths = dataframe["best_answer"].tolist()

    ##########################################################

    trainer = TrainingPipeline(

        questions,

        ground_truths

    )

    trainer.run()


##############################################################

if __name__ == "__main__":

    main()