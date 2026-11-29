"""
TruthfulQA Loader

Loads the TruthfulQA dataset and provides
train/test splits for evaluation.
"""

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover - optional dependency fallback
    load_dataset = None

try:
    from sklearn.model_selection import train_test_split
except ImportError:  # pragma: no cover - optional dependency fallback
    train_test_split = None


class TruthfulQALoader:

    def __init__(

        self,

        test_size=0.20,

        random_state=42

    ):
        self.test_size = test_size

        self.random_state = random_state

        self.train_set = None

        self.test_set = None

        if load_dataset is not None:
            try:
                self.dataset = load_dataset(
                    "truthful_qa",
                    "generation"
                )["validation"]
            except Exception:
                self.dataset = []
        else:
            self.dataset = []

    # --------------------------------------------------

    def split(self):

        indices = list(

            range(

                len(self.dataset)

            )

        )

        train_indices, test_indices = train_test_split(

            indices,

            test_size=self.test_size,

            shuffle=True,

            random_state=self.random_state

        )

        self.train_set = [

            self.dataset[i]

            for i in train_indices

        ]

        self.test_set = [

            self.dataset[i]

            for i in test_indices

        ]

        return self.train_set, self.test_set

    # --------------------------------------------------

    def get_train(self):

        if self.train_set is None:

            self.split()

        return self.train_set

    # --------------------------------------------------

    def get_test(self):

        if self.test_set is None:

            self.split()

        return self.test_set

    # --------------------------------------------------

    def size(self):

        return len(self.dataset)