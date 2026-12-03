"""Split response examples by question, not by individual response."""

from pathlib import Path
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA = Path(__file__).resolve().parent / "datasets"


def question_key(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Every row requires a nonempty question")
    normalized = unicodedata.normalize("NFKC", question).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def grouped_split(frame, test_size=0.2, random_state=42):
    if frame.empty or not {"question", "accepted"}.issubset(frame.columns):
        raise ValueError("Expected nonempty question and accepted columns")
    if not frame["accepted"].isin([0, 1]).all():
        raise ValueError("Accepted labels must be binary")
    groups = frame["question"].map(question_key)
    if groups.nunique() < 2:
        raise ValueError("At least two distinct questions are required")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train, test = next(splitter.split(frame, groups=groups))
    a, b = frame.iloc[train].copy(), frame.iloc[test].copy()
    if set(a.question.map(question_key)) & set(b.question.map(question_key)):
        raise RuntimeError("Question overlap detected")
    if a.accepted.nunique() != 2 or b.accepted.nunique() != 2:
        raise ValueError("Both partitions must contain both classes; revise split protocol")
    return a, b


class DatasetSplitter:
    def __init__(self, dataset_path=DATA / "training_dataset.csv",
                 train_path=DATA / "grouped" / "train.csv",
                 test_path=DATA / "grouped" / "test.csv",
                 test_size=0.20, random_state=42):
        self.dataset_path = Path(dataset_path)
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self.test_size = test_size
        self.random_state = random_state

    def split(self):
        frame = pd.read_csv(self.dataset_path)
        train, test = grouped_split(frame, self.test_size, self.random_state)
        for path, part in [(self.train_path, train), (self.test_path, test)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            part.to_csv(path, index=False)
        return {
            "total_samples": len(frame), "training_samples": len(train),
            "testing_samples": len(test), "accepted_train": int(train.accepted.sum()),
            "accepted_test": int(test.accepted.sum()),
            "train_path": str(self.train_path), "test_path": str(self.test_path),
            "unique_train_questions": train.question.map(question_key).nunique(),
            "unique_test_questions": test.question.map(question_key).nunique(),
            "question_overlap": 0,
        }

    def load_train(self):
        return pd.read_csv(self.train_path)

    def load_test(self):
        return pd.read_csv(self.test_path)

    def statistics(self):
        train, test = self.load_train(), self.load_test()
        return {
            "train_samples": len(train), "test_samples": len(test),
            "train_accept_rate": train.accepted.mean(),
            "test_accept_rate": test.accepted.mean(),
            "question_overlap": len(set(train.question.map(question_key)) &
                                    set(test.question.map(question_key))),
        }


if __name__ == "__main__":
    print(DatasetSplitter().split())
