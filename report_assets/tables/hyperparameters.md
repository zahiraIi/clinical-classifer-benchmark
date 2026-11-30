| dataset | classifier | train_pct | best_params |
| --- | --- | --- | --- |
| cdc | knn | 20 | {"n_neighbors": 51, "weights": "uniform"} (2/3) |
| cdc | knn | 50 | {"n_neighbors": 51, "weights": "uniform"} (2/3) |
| cdc | knn | 80 | {"n_neighbors": 101, "weights": "uniform"} (2/3) |
| cdc | lightgbm | 20 | {"bagging_fraction": 1.0, "learning_rate": 0.03, "n_estimators": 200, "num_leaves": 7} (2/3) |
| cdc | lightgbm | 50 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7} (2/3) |
| cdc | lightgbm | 80 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 100, "num_leaves": 7} (1/3) |
| cdc | logreg | 20 | {"C": 0.01, "penalty": "l2"} (2/3) |
| cdc | logreg | 50 | {"C": 0.01, "penalty": "l1"} (1/3) |
| cdc | logreg | 80 | {"C": 0.01, "penalty": "l1"} (1/3) |
| cdc | mlp | 20 | {"depth": 2, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 256} (1/3) |
| cdc | mlp | 50 | {"depth": 1, "learning_rate": 0.003, "weight_decay": 0.0, "width": 64} (1/3) |
| cdc | mlp | 80 | {"depth": 3, "learning_rate": 0.0003, "weight_decay": 0.01, "width": 256} (1/3) |
| cdc | rf | 20 | {"max_features": 0.5, "min_samples_leaf": 20, "n_estimators": 500} (2/3) |
| cdc | rf | 50 | {"max_features": 0.5, "min_samples_leaf": 20, "n_estimators": 200} (2/3) |
| cdc | rf | 80 | {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200} (3/3) |
| cdc | svm | 20 | {"C": 0.1, "gamma": 0.0001} (2/3) |
| cdc | svm | 50 | {"C": 10, "gamma": 0.01} (2/3) |
| cdc | svm | 80 | {"C": 10, "gamma": 0.01} (2/3) |
| cdc | xgboost | 20 | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 100, "subsample": 0.7} (1/3) |
| cdc | xgboost | 50 | {"learning_rate": 0.3, "max_depth": 3, "n_estimators": 25, "subsample": 1.0} (1/3) |
| cdc | xgboost | 80 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 100, "subsample": 1.0} (1/3) |
| diabetes130 | knn | 20 | {"n_neighbors": 21, "weights": "uniform"} (2/3) |
| diabetes130 | knn | 50 | {"n_neighbors": 21, "weights": "uniform"} (2/3) |
| diabetes130 | knn | 80 | {"n_neighbors": 101, "weights": "uniform"} (1/3) |
| diabetes130 | lightgbm | 20 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 25, "num_leaves": 7} (1/3) |
| diabetes130 | lightgbm | 50 | {"bagging_fraction": 0.7, "learning_rate": 0.1, "n_estimators": 25, "num_leaves": 7} (1/3) |
| diabetes130 | lightgbm | 80 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 400, "num_leaves": 7} (2/3) |
| diabetes130 | logreg | 20 | {"C": 0.1, "penalty": "l1"} (1/3) |
| diabetes130 | logreg | 50 | {"C": 0.1, "penalty": "l2"} (1/3) |
| diabetes130 | logreg | 80 | {"C": 0.01, "penalty": "l1"} (2/3) |
| diabetes130 | mlp | 20 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 64} (3/3) |
| diabetes130 | mlp | 50 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 64} (2/3) |
| diabetes130 | mlp | 80 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 256} (2/3) |
| diabetes130 | rf | 20 | {"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 200} (2/3) |
| diabetes130 | rf | 50 | {"max_features": 0.2, "min_samples_leaf": 1, "n_estimators": 200} (1/3) |
| diabetes130 | rf | 80 | {"max_features": "sqrt", "min_samples_leaf": 1, "n_estimators": 200} (1/3) |
| diabetes130 | svm | 20 | {"C": 0.1, "gamma": 0.0001} (3/3) |
| diabetes130 | svm | 50 | {"C": 1, "gamma": 0.1} (1/3) |
| diabetes130 | svm | 80 | {"C": 0.1, "gamma": 0.0001} (3/3) |
| diabetes130 | xgboost | 20 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 400, "subsample": 0.7} (1/3) |
| diabetes130 | xgboost | 50 | {"learning_rate": 0.03, "max_depth": 6, "n_estimators": 100, "subsample": 1.0} (1/3) |
| diabetes130 | xgboost | 80 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 25, "subsample": 0.7} (1/3) |
| mi | knn | 20 | {"n_neighbors": 11, "weights": "uniform"} (3/3) |
| mi | knn | 50 | {"n_neighbors": 11, "weights": "uniform"} (2/3) |
| mi | knn | 80 | {"n_neighbors": 3, "weights": "uniform"} (1/3) |
| mi | lightgbm | 20 | {"bagging_fraction": 1.0, "learning_rate": 0.1, "n_estimators": 100, "num_leaves": 7} (1/3) |
| mi | lightgbm | 50 | {"bagging_fraction": 0.7, "learning_rate": 0.1, "n_estimators": 100, "num_leaves": 31} (1/3) |
| mi | lightgbm | 80 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 800, "num_leaves": 31} (1/3) |
| mi | logreg | 20 | {"C": 0.1, "penalty": "l1"} (2/3) |
| mi | logreg | 50 | {"C": 0.1, "penalty": "l1"} (2/3) |
| mi | logreg | 80 | {"C": 0.1, "penalty": "l1"} (3/3) |
| mi | mlp | 20 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 256} (1/3) |
| mi | mlp | 50 | {"depth": 1, "learning_rate": 0.003, "weight_decay": 0.0, "width": 64} (1/3) |
| mi | mlp | 80 | {"depth": 2, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 256} (1/3) |
| mi | rf | 20 | {"max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200} (1/3) |
| mi | rf | 50 | {"max_features": 0.2, "min_samples_leaf": 1, "n_estimators": 500} (1/3) |
| mi | rf | 80 | {"max_features": 0.5, "min_samples_leaf": 1, "n_estimators": 200} (1/3) |
| mi | svm | 20 | {"C": 0.1, "gamma": 0.0001} (2/3) |
| mi | svm | 50 | {"C": 10, "gamma": 0.01} (1/3) |
| mi | svm | 80 | {"C": 100, "gamma": 0.0001} (2/3) |
| mi | xgboost | 20 | {"learning_rate": 0.3, "max_depth": 3, "n_estimators": 200, "subsample": 1.0} (1/3) |
| mi | xgboost | 50 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 400, "subsample": 0.7} (2/3) |
| mi | xgboost | 80 | {"learning_rate": 0.1, "max_depth": 6, "n_estimators": 400, "subsample": 1.0} (1/3) |
| sepsis | knn | 20 | {"n_neighbors": 11, "weights": "uniform"} (2/3) |
| sepsis | knn | 50 | {"n_neighbors": 11, "weights": "uniform"} (2/3) |
| sepsis | knn | 80 | {"n_neighbors": 21, "weights": "uniform"} (2/3) |
| sepsis | lightgbm | 20 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 25, "num_leaves": 7} (3/3) |
| sepsis | lightgbm | 50 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 25, "num_leaves": 7} (3/3) |
| sepsis | lightgbm | 80 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 25, "num_leaves": 7} (3/3) |
| sepsis | logreg | 20 | {"C": 0.0001, "penalty": "l2"} (3/3) |
| sepsis | logreg | 50 | {"C": 0.0001, "penalty": "l2"} (3/3) |
| sepsis | logreg | 80 | {"C": 0.0001, "penalty": "l2"} (3/3) |
| sepsis | mlp | 20 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 64} (3/3) |
| sepsis | mlp | 50 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 64} (3/3) |
| sepsis | mlp | 80 | {"depth": 1, "learning_rate": 0.0003, "weight_decay": 0.0, "width": 64} (3/3) |
| sepsis | rf | 20 | {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200} (3/3) |
| sepsis | rf | 50 | {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200} (3/3) |
| sepsis | rf | 80 | {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200} (3/3) |
| sepsis | svm | 20 | {"C": 0.1, "gamma": 0.0001} (3/3) |
| sepsis | svm | 50 | {"C": 0.1, "gamma": 0.0001} (3/3) |
| sepsis | svm | 80 | {"C": 0.1, "gamma": 0.0001} (3/3) |
| sepsis | xgboost | 20 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 25, "subsample": 0.7} (3/3) |
| sepsis | xgboost | 50 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 25, "subsample": 0.7} (1/3) |
| sepsis | xgboost | 80 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 25, "subsample": 0.7} (2/3) |
| support2 | knn | 20 | {"n_neighbors": 21, "weights": "uniform"} (1/3) |
| support2 | knn | 50 | {"n_neighbors": 21, "weights": "distance"} (2/3) |
| support2 | knn | 80 | {"n_neighbors": 21, "weights": "uniform"} (2/3) |
| support2 | lightgbm | 20 | {"bagging_fraction": 1.0, "learning_rate": 0.1, "n_estimators": 50, "num_leaves": 7} (1/3) |
| support2 | lightgbm | 50 | {"bagging_fraction": 0.7, "learning_rate": 0.1, "n_estimators": 25, "num_leaves": 7} (1/3) |
| support2 | lightgbm | 80 | {"bagging_fraction": 0.7, "learning_rate": 0.03, "n_estimators": 400, "num_leaves": 7} (1/3) |
| support2 | logreg | 20 | {"C": 0.1, "penalty": "l1"} (1/3) |
| support2 | logreg | 50 | {"C": 0.1, "penalty": "l1"} (1/3) |
| support2 | logreg | 80 | {"C": 0.01, "penalty": "l2"} (1/3) |
| support2 | mlp | 20 | {"depth": 3, "learning_rate": 0.003, "weight_decay": 0.01, "width": 64} (1/3) |
| support2 | mlp | 50 | {"depth": 1, "learning_rate": 0.003, "weight_decay": 0.0, "width": 64} (1/3) |
| support2 | mlp | 80 | {"depth": 1, "learning_rate": 0.003, "weight_decay": 0.0, "width": 256} (2/3) |
| support2 | rf | 20 | {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 200} (1/3) |
| support2 | rf | 50 | {"max_features": 0.2, "min_samples_leaf": 20, "n_estimators": 500} (2/3) |
| support2 | rf | 80 | {"max_features": "sqrt", "min_samples_leaf": 5, "n_estimators": 500} (1/3) |
| support2 | svm | 20 | {"C": 100, "gamma": 0.0001} (1/3) |
| support2 | svm | 50 | {"C": 100, "gamma": 0.0001} (1/3) |
| support2 | svm | 80 | {"C": 10, "gamma": 0.001} (2/3) |
| support2 | xgboost | 20 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 100, "subsample": 0.7} (1/3) |
| support2 | xgboost | 50 | {"learning_rate": 0.1, "max_depth": 3, "n_estimators": 100, "subsample": 0.7} (1/3) |
| support2 | xgboost | 80 | {"learning_rate": 0.03, "max_depth": 3, "n_estimators": 400, "subsample": 0.7} (1/3) |
