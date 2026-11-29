"""
Model Manager

Handles saving and loading of trained
XGBoost models.

This keeps model persistence separate
from training and prediction.
"""

import os
import pickle
from pathlib import Path

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    joblib = None
    JOBLIB_AVAILABLE = False


class ModelManager:

    def __init__(

        self,

        model_directory="models"

    ):

        self.model_directory = model_directory
        self.project_root = Path(__file__).resolve().parents[1]
        self.primary_directory = self.project_root / self.model_directory
        self.primary_directory.mkdir(parents=True, exist_ok=True)

    def _candidate_paths(self, model_name):

        if os.path.isabs(model_name) or "/" in model_name or "\\" in model_name:
            return [Path(model_name)]

        return [
            Path(self.model_directory) / model_name,
            self.project_root / self.model_directory / model_name,
            self.project_root / "training" / self.model_directory / model_name,
            Path.cwd() / self.model_directory / model_name,
        ]

    # --------------------------------------------------

    def save_model(

        self,

        model,

        model_name="xgboost_model.pkl"

    ):

        model_path = self.primary_directory / model_name
        model_path.parent.mkdir(parents=True, exist_ok=True)

        if JOBLIB_AVAILABLE:
            joblib.dump(
                model,
                model_path
            )
        else:
            with open(model_path, "wb") as handle:
                pickle.dump(model, handle)

        return str(model_path)

    # --------------------------------------------------

    def load_model(

        self,

        model_name="xgboost_model.pkl"

    ):

        for candidate_path in self._candidate_paths(model_name):

            if candidate_path.exists():
                try:
                    if JOBLIB_AVAILABLE:
                        return joblib.load(candidate_path)
                    with open(candidate_path, "rb") as handle:
                        return pickle.load(handle)
                except (ModuleNotFoundError, ImportError, EOFError):
                    return None

        searched_paths = ", ".join(str(path) for path in self._candidate_paths(model_name))

        raise FileNotFoundError(

            f"Model not found: {model_name}. Searched: {searched_paths}"

        )

    # --------------------------------------------------

    def model_exists(

        self,

        model_name="xgboost_model.pkl"

    ):

        return any(

            candidate_path.exists()

            for candidate_path in self._candidate_paths(model_name)

        )

    # --------------------------------------------------

    def delete_model(

        self,

        model_name="xgboost_model.pkl"

    ):

        for candidate_path in self._candidate_paths(model_name):

            if candidate_path.exists():

                candidate_path.unlink()

                return True

        return False

    # --------------------------------------------------

    def list_models(self):

        models = []

        for directory in [self.primary_directory, self.project_root / "training" / self.model_directory]:

            if directory.exists():

                for file in directory.iterdir():

                    if file.is_file() and file.suffix == ".pkl":

                        models.append(file.name)

        return sorted(set(models))

    # --------------------------------------------------

    def latest_model(self):

        models = self.list_models()

        if len(models) == 0:

            return None

        return models[-1]