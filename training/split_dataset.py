from dataset_splitter import DatasetSplitter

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