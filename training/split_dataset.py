# Support module execution and the historical direct-script entry point.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.dataset_splitter import DatasetSplitter

def main():

    splitter = DatasetSplitter()

    result = splitter.split()

    print("\n" + "=" * 60)
    print("DATASET SPLIT COMPLETED")
    print("=" * 60)

    for key, value in result.items():
        print(f"{key:<20}: {value}")

if __name__ == "__main__":
    main()