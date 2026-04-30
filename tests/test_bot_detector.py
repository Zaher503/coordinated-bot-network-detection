import unittest

import pandas as pd

from src.bot_detector import (
    DERIVED_FEATURES,
    METADATA_FEATURES,
    ML_FEATURES,
    build_ml_feature_matrix,
    cross_validate_models,
    feature_importances,
    train_final_model,
)


class BuildMlFeatureMatrixTests(unittest.TestCase):
    def test_builds_metadata_only_feature_matrix(self) -> None:
        users_df = pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "label": 1,
                    "statuses_count": 20,
                    "followers_count": 10,
                    "friends_count": 5,
                    "favourites_count": 2,
                    "listed_count": 1,
                    "account_age_days": 10,
                    "default_profile": 0,
                    "default_profile_image": 1,
                    "geo_enabled": 0,
                    "verified": 0,
                    "protected": 0,
                },
                {
                    "user_id": "u2",
                    "label": 0,
                    "statuses_count": 7,
                    "followers_count": 0,
                    "friends_count": 0,
                    "account_age_days": 0,
                    "verified": 1,
                },
            ]
        )

        feat_df = build_ml_feature_matrix(users_df)

        self.assertEqual(list(feat_df.columns), ML_FEATURES + ["label"])
        self.assertAlmostEqual(feat_df.loc["u1", "followers_friends_ratio"], 2.0, places=6)
        self.assertAlmostEqual(feat_df.loc["u1", "tweets_per_day"], 2.0, places=6)
        self.assertEqual(feat_df.loc["u2", "followers_friends_ratio"], 0.0)
        self.assertEqual(feat_df.loc["u2", "tweets_per_day"], 0.0)
        self.assertTrue(pd.isna(feat_df.loc["u2", "default_profile"]))
        self.assertNotIn("hub_score", feat_df.columns)
        self.assertNotIn("out_degree", feat_df.columns)

    def test_missing_label_defaults_to_unknown(self) -> None:
        users_df = pd.DataFrame(
            [
                {
                    "user_id": "u1",
                    "followers_count": 1,
                    "friends_count": 2,
                    "statuses_count": 3,
                    "account_age_days": 4,
                }
            ]
        )

        feat_df = build_ml_feature_matrix(users_df)

        self.assertEqual(feat_df.loc["u1", "label"], -1)


class ClassifierSmokeTests(unittest.TestCase):
    def test_metadata_only_models_train_and_report_importances(self) -> None:
        rows = []
        for i in range(6):
            rows.append(
                {
                    "user_id": f"bot_{i}",
                    "label": 1,
                    "statuses_count": 400 + i * 10,
                    "followers_count": 20 + i,
                    "friends_count": 500 + i * 5,
                    "favourites_count": 2,
                    "listed_count": 0,
                    "account_age_days": 30 + i,
                    "default_profile": 1,
                    "default_profile_image": 1,
                    "geo_enabled": 0,
                    "verified": 0,
                    "protected": 0,
                }
            )
            rows.append(
                {
                    "user_id": f"human_{i}",
                    "label": 0,
                    "statuses_count": 80 + i,
                    "followers_count": 300 + i * 20,
                    "friends_count": 120 + i * 3,
                    "favourites_count": 40,
                    "listed_count": 5,
                    "account_age_days": 300 + i * 10,
                    "default_profile": 0,
                    "default_profile_image": 0,
                    "geo_enabled": 1,
                    "verified": 0,
                    "protected": 0,
                }
            )

        feat_df = build_ml_feature_matrix(pd.DataFrame(rows))

        cv_results = cross_validate_models(feat_df, n_folds=3, seed=42)
        self.assertEqual(set(cv_results.keys()), {"logistic_regression", "random_forest"})

        model = train_final_model(feat_df, model_name="random_forest", seed=42)
        fi_df = feature_importances(model)

        self.assertFalse(fi_df.empty)
        self.assertTrue(set(fi_df["feature"]).issubset(set(METADATA_FEATURES + DERIVED_FEATURES)))
        self.assertFalse({"hub_score", "pagerank", "out_degree"} & set(fi_df["feature"]))


if __name__ == "__main__":
    unittest.main()
