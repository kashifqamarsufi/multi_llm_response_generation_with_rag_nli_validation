# Support module execution and the historical direct-script entry point.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.evaluate_model import ModelEvaluator

def main():

    evaluator = ModelEvaluator()

    results = evaluator.evaluate()

    evaluator.print_results(results)

if __name__ == "__main__":

    main()