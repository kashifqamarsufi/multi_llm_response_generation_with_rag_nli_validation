from evaluate_model import ModelEvaluator

def main():

    evaluator = ModelEvaluator()

    results = evaluator.evaluate()

    evaluator.print_results(results)

if __name__ == "__main__":

    main()