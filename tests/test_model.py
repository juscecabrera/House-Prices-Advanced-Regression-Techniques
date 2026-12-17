import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model import (
    ENGINEERED_FEATURES,
    ID_COLUMN,
    TARGET_COLUMN,
    add_engineered_features,
    make_house_record,
    make_submission,
    predict_dataframe,
    predict_prices,
    rmse_log,
    train_model,
)


def make_synthetic_houses(n_rows: int = 40, include_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    neighborhoods = ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst"]
    zoning = ["RL", "RM", "FV"]
    quality = ["Fa", "TA", "Gd", "Ex"]

    data = {
        "Id": np.arange(1, n_rows + 1),
        "MSSubClass": rng.choice([20, 60, 120], n_rows),
        "MSZoning": rng.choice(zoning, n_rows),
        "LotFrontage": rng.uniform(40, 100, n_rows),
        "LotArea": rng.integers(3000, 15000, n_rows),
        "Neighborhood": rng.choice(neighborhoods, n_rows),
        "BldgType": rng.choice(["1Fam", "Duplex", "TwnhsE"], n_rows),
        "OverallQual": rng.integers(3, 10, n_rows),
        "OverallCond": rng.integers(4, 9, n_rows),
        "YearBuilt": rng.integers(1950, 2010, n_rows),
        "YearRemodAdd": rng.integers(1970, 2010, n_rows),
        "ExterQual": rng.choice(quality, n_rows),
        "KitchenQual": rng.choice(quality, n_rows),
        "CentralAir": rng.choice(["Y", "N"], n_rows),
        "TotalBsmtSF": rng.integers(0, 2000, n_rows),
        "1stFlrSF": rng.integers(600, 2000, n_rows),
        "2ndFlrSF": rng.integers(0, 900, n_rows),
        "GrLivArea": rng.integers(800, 2800, n_rows),
        "FullBath": rng.integers(1, 3, n_rows),
        "HalfBath": rng.integers(0, 2, n_rows),
        "BsmtFullBath": rng.integers(0, 2, n_rows),
        "BsmtHalfBath": rng.integers(0, 2, n_rows),
        "GarageCars": rng.integers(0, 3, n_rows),
        "GarageArea": rng.integers(0, 800, n_rows),
        "WoodDeckSF": rng.integers(0, 300, n_rows),
        "OpenPorchSF": rng.integers(0, 200, n_rows),
        "EnclosedPorch": rng.integers(0, 100, n_rows),
        "3SsnPorch": rng.integers(0, 50, n_rows),
        "ScreenPorch": rng.integers(0, 50, n_rows),
        "PoolArea": rng.choice([0, 0, 0, 400], n_rows),
        "Fireplaces": rng.integers(0, 2, n_rows),
        "TotRmsAbvGrd": rng.integers(4, 10, n_rows),
        "YrSold": rng.integers(2006, 2011, n_rows),
    }
    frame = pd.DataFrame(data)
    # Quelques valeurs manquantes réalistes à tester.
    frame.loc[0, "LotFrontage"] = np.nan
    frame.loc[1, "ExterQual"] = np.nan
    if include_target:
        frame[TARGET_COLUMN] = (
            50_000
            + frame["OverallQual"] * 15_000
            + frame["GrLivArea"] * 60
            + rng.normal(0, 10_000, n_rows)
        ).clip(lower=30_000)
    return frame


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.houses = make_synthetic_houses()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.temp_path = Path(self.temp_dir.name)
        self.train_path = self.temp_path / "train.csv"
        self.houses.to_csv(self.train_path, index=False)

    def test_add_engineered_features_computes_expected_columns(self) -> None:
        enriched = add_engineered_features(self.houses)
        for column in ENGINEERED_FEATURES:
            self.assertIn(column, enriched.columns)

        first = enriched.iloc[0]
        expected_total_sf = (
            self.houses.loc[0, "TotalBsmtSF"]
            + self.houses.loc[0, "1stFlrSF"]
            + self.houses.loc[0, "2ndFlrSF"]
        )
        self.assertAlmostEqual(float(first["TotalSF"]), float(expected_total_sf))
        self.assertAlmostEqual(
            float(first["HouseAge"]),
            float(self.houses.loc[0, "YrSold"] - self.houses.loc[0, "YearBuilt"]),
        )
        self.assertIn(int(first["HasPool"]), (0, 1))

    def test_add_engineered_features_accepts_missing_source_columns(self) -> None:
        minimal = pd.DataFrame({"Id": [1], "OverallQual": [7]})
        enriched = add_engineered_features(minimal)
        self.assertEqual(float(enriched.loc[0, "TotalSF"]), 0.0)
        self.assertEqual(int(enriched.loc[0, "HasGarage"]), 0)

    def test_train_and_predict_return_positive_prices(self) -> None:
        model = train_model(self.train_path)
        predictions = predict_prices(model, self.houses.drop(columns=[TARGET_COLUMN]))
        self.assertEqual(len(predictions), len(self.houses))
        self.assertTrue(np.all(predictions > 0))
        self.assertTrue(np.all(np.isfinite(predictions)))

        result = predict_dataframe(model, self.houses.head(3))
        self.assertEqual(list(result.columns), [ID_COLUMN, TARGET_COLUMN])
        self.assertEqual(result[ID_COLUMN].tolist(), [1, 2, 3])

    def test_prediction_handles_missing_columns_and_unseen_categories(self) -> None:
        model = train_model(self.train_path)
        reduced = self.houses.head(2).drop(columns=["LotArea", "ExterQual"]).copy()
        reduced.loc[0, "Neighborhood"] = "QuartierInconnu"
        predictions = predict_prices(model, reduced)
        self.assertEqual(len(predictions), 2)
        self.assertTrue(np.all(predictions > 0))

    def test_make_submission_writes_expected_columns(self) -> None:
        model = train_model(self.train_path)
        test_path = self.temp_path / "test.csv"
        output_path = self.temp_path / "submission.csv"
        self.houses.drop(columns=[TARGET_COLUMN]).head(5).to_csv(test_path, index=False)

        submission = make_submission(model, test_path, output_path)

        self.assertTrue(output_path.is_file())
        saved = pd.read_csv(output_path)
        self.assertEqual(list(saved.columns), [ID_COLUMN, TARGET_COLUMN])
        self.assertEqual(len(saved), 5)
        self.assertEqual(len(submission), 5)
        self.assertTrue((saved[TARGET_COLUMN] > 0).all())

    def test_train_model_rejects_missing_target_and_missing_file(self) -> None:
        no_target_path = self.temp_path / "no_target.csv"
        self.houses.drop(columns=[TARGET_COLUMN]).to_csv(no_target_path, index=False)
        with self.assertRaisesRegex(ValueError, "SalePrice"):
            train_model(no_target_path)

        with self.assertRaises(FileNotFoundError):
            train_model(self.temp_path / "absent.csv")

        negative_path = self.temp_path / "negative.csv"
        negative = self.houses.copy()
        negative.loc[0, TARGET_COLUMN] = -10
        negative.to_csv(negative_path, index=False)
        with self.assertRaisesRegex(ValueError, "strictement positifs"):
            train_model(negative_path)

    def test_make_house_record_uses_defaults_and_overrides(self) -> None:
        model = train_model(self.train_path)
        record = make_house_record(model, {"GrLivArea": 2000, "OverallQual": 8})
        self.assertEqual(float(record.loc[0, "GrLivArea"]), 2000.0)
        self.assertEqual(float(record.loc[0, "OverallQual"]), 8.0)
        self.assertEqual(len(record.columns), len(model.raw_columns))
        prediction = predict_prices(model, record)
        self.assertEqual(len(prediction), 1)
        self.assertGreater(float(prediction[0]), 0.0)

    def test_rmse_log_is_zero_for_perfect_prediction(self) -> None:
        prices = np.array([100_000.0, 200_000.0])
        self.assertAlmostEqual(rmse_log(prices, prices), 0.0)
        self.assertGreater(rmse_log(prices, prices * 1.1), 0.0)


if __name__ == "__main__":
    unittest.main()
