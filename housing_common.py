from copy import deepcopy
from typing import Any,cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    KFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder
from sklearn.base import clone, BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from IPython.display import display

def fill_absent_values(X: pd.DataFrame) -> pd.DataFrame:
    """Fill the NAs with known values"""
    absent_values = {
        "Alley": "No Alley Access",
        "BsmtCond": "No Basement",
        "BsmtExposure": "No Basement",
        "BsmtFinType1": "No Basement",
        "BsmtFinType2": "No Basement",
        "BsmtQual": "No Basement",
        "Fence": "No Fence",
        "FireplaceQu": "No Fireplace",
        "GarageCond" : "No Garage",
        "GarageFinish" : "No Garage",
        "GarageQual" : "No Garage",
        "GarageType" : "No Garage",
        "MiscFeature": "None",
        "PoolQC": "No Pool",
    }
    X = X.copy()
    X = X.fillna(absent_values)
    return X

def clean_features(X):
    """Clean up missing values based upon what is known or can be inferred from the dataset"""
    X = X.copy()
    basement_cols = [
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "BsmtFullBath", "BsmtHalfBath",
    ]

    no_basement = X["BsmtQual"].eq("No Basement")
    X.loc[no_basement, basement_cols] = X.loc[no_basement, basement_cols].fillna(0)


    mask = X["Electrical"].isna() & X["YearBuilt"].gt(1965)
    X.loc[mask, "Electrical"] = "SBrkr"

    mask = (X["GarageQual"].isna() | X["GarageQual"].eq("No Garage")) & X["GarageArea"].isna()
    X.loc[mask, "GarageArea"] = 0

    mask = (X["GarageQual"].isna() | X["GarageQual"].eq("No Garage")) & X["GarageCars"].isna()
    X.loc[mask, "GarageCars"] = 0

    mask = (X["GarageQual"].isna() | X["GarageQual"].eq("No Garage")) & X["GarageYrBlt"].isna()
    X.loc[mask, "GarageYrBlt"] = 0

    X["LotFrontage_Missing"] = X["LotFrontage"].isna()

    zero_area = X["MasVnrArea"].eq(0)
    X["MasVnrType_Missing"] = X["MasVnrType"].isna()
    X.loc[X["MasVnrType_Missing"] & zero_area, "MasVnrType"] = "No Veneer"
    X.loc[X["MasVnrType_Missing"] & ~zero_area, "MasVnrType"] = "Unknown"

    return X

def create_column_configuration() -> dict:

    """Create the column configuration"""
    columns_by_type = {
        "nominal": [
            "MSSubClass", "MSZoning", "Street", "Alley", "LandContour",
            "LotConfig", "Neighborhood", "Condition1", "Condition2",
            "BldgType", "HouseStyle", "RoofStyle", "RoofMatl",
            "Exterior1st", "Exterior2nd", "MasVnrType", "Foundation",
            "Heating", "CentralAir", "GarageType", "MiscFeature",
            "SaleType", "SaleCondition",
        ],
        "continuous": [
            "LotFrontage", "LotArea", "MasVnrArea", "BsmtFinSF1",
            "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF",
            "2ndFlrSF", "LowQualFinSF", "GrLivArea", "GarageArea",
            "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch",
            "ScreenPorch", "PoolArea", "MiscVal", "SalePrice",
        ],
        "discrete": [
            "YearBuilt", "YearRemodAdd", "BsmtFullBath", "BsmtHalfBath",
            "FullBath", "HalfBath", "BedroomAbvGr", "KitchenAbvGr",
            "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", "GarageCars",
            "MoSold", "YrSold",
        ],
    }

    quality_order = ["Po", "Fa", "TA", "Gd", "Ex"]
    basement_finish_order = [
        "No Basement", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ",
    ]

    ordinal_orders = {
        "LotShape": ["IR3", "IR2", "IR1", "Reg"],
        "Utilities": ["ELO", "NoSeWa", "NoSewr", "AllPub"],
        "LandSlope": ["Gtl", "Mod", "Sev"],
        "OverallQual": list(range(1, 11)),
        "OverallCond": list(range(1, 11)),
        "ExterQual": quality_order,
        "ExterCond": quality_order,
        "BsmtQual": ["No Basement", *quality_order],
        "BsmtCond": ["No Basement", *quality_order],
        "BsmtExposure": ["No Basement", "No", "Mn", "Av", "Gd"],
        "BsmtFinType1": basement_finish_order,
        "BsmtFinType2": basement_finish_order,
        "HeatingQC": quality_order,
        "Electrical": ["Mix", "FuseP", "FuseF", "FuseA", "SBrkr"],
        "KitchenQual": quality_order,
        "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
        "FireplaceQu": ["No Fireplace", *quality_order],
        "GarageFinish": ["No Garage", "Unf", "RFn", "Fin"],
        "GarageQual": ["No Garage", *quality_order],
        "GarageCond": ["No Garage", *quality_order],
        "PavedDrive": ["N", "P", "Y"],
        "PoolQC": ["No Pool", "Fa", "TA", "Gd", "Ex"],
        "Fence": ["No Fence", "MnWw", "GdWo", "MnPrv", "GdPrv"],
    }

    imputation_by_column = {
        "Exterior1st": "most_frequent",
        "Exterior2nd": "most_frequent",
        "Functional": "most_frequent",
        "KitchenQual": "most_frequent",
        "LotFrontage": "median",
        "MSZoning": "most_frequent",
        "MasVnrArea": "median",
        "SaleType": "most_frequent",
        "Utilities": "most_frequent",
    }

    column_config = {
        column: {
            "type": feature_type,
            "imputation": imputation_by_column.get(column),
        }
        for feature_type, columns in columns_by_type.items()
        for column in columns
    }

    column_config.update({
        column: {
            "type": "ordinal",
            "imputation": imputation_by_column.get(column),
            "order": order.copy(),
        }
        for column, order in ordinal_orders.items()
    })
    return column_config

class TrainingCategories(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        self.categories_ = {
            column: pd.Index(values.dropna().unique())
            for column, values in X.items()
        }
        return self

    def transform(self, X):
        result = X.copy()
        for column, categories in self.categories_.items():
            result[column] = pd.Categorical(result[column], categories=categories)
        return result

def build_native_pipeline(column_config, regressor) -> Pipeline:
    """Configures and build the pipelie"""

    numeric_features = [feature for feature in column_config
                        if
                        (column_config[feature]["type"] == "discrete" or column_config[feature]["type"] == "continuous")
                        and column_config[feature]["imputation"] is not None]
    nominal_features = [feature for feature in column_config if column_config[feature]["type"] == "nominal"]
    ordinal_features = [feature for feature in column_config if column_config[feature]["type"] == "ordinal"]
    ordinal_features_orders = [column_config[feature]["order"] for feature in ordinal_features]

    clean_transformer = Pipeline(steps=[
        ("fill_absent_values", FunctionTransformer(fill_absent_values)),
        ("clean_features", FunctionTransformer(clean_features)),
    ])

    numeric_transformer = Pipeline(steps=[
        ("discrete_imputer", SimpleImputer(strategy="median"))
    ])

    # def as_categories(frame):
    #     return frame.astype("category")

    nominal_transformer = TrainingCategories()


    # nominal_transformer = Pipeline(steps=[
    #     ("nominal_imputer", SimpleImputer(strategy="most_frequent")),
    #     ("nominal_encoder", OneHotEncoder(drop=None, handle_unknown="ignore")),
    # ])
    ordinal_transformer = Pipeline(steps=[
        #("ordinal_imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal_encoder", OrdinalEncoder(categories=ordinal_features_orders, handle_unknown="use_encoded_value", unknown_value=np.nan)),
    ])
    preprocessing = ColumnTransformer(
        transformers=[
            #("numeric", numeric_transformer, numeric_features),
            ("nominal", nominal_transformer, nominal_features),
            ("ordinal", ordinal_transformer, ordinal_features),
        ],
        remainder="passthrough",
    ).set_output(transform="pandas")

    model = Pipeline(steps=[
        ("clean_transformer", clean_transformer),
        ("preprocessing", preprocessing),
        ("regressor", regressor),
    ])
    return model

def build_pipeline(column_config, regressor) -> Pipeline:
    """Configures and build the pipelie"""

    numeric_features = [feature for feature in column_config
                        if
                        (column_config[feature]["type"] == "discrete" or column_config[feature]["type"] == "continuous")
                        and column_config[feature]["imputation"] is not None]
    nominal_features = [feature for feature in column_config if column_config[feature]["type"] == "nominal"]
    ordinal_features = [feature for feature in column_config if column_config[feature]["type"] == "ordinal"]
    ordinal_features_orders = [column_config[feature]["order"] for feature in ordinal_features]

    clean_transformer = Pipeline(steps=[
        ("fill_absent_values", FunctionTransformer(fill_absent_values)),
        ("clean_features", FunctionTransformer(clean_features)),
    ])

    numeric_transformer = Pipeline(steps=[
        ("discrete_imputer", SimpleImputer(strategy="median"))
    ])

    nominal_transformer = Pipeline(steps=[
        ("nominal_imputer", SimpleImputer(strategy="most_frequent")),
        ("nominal_encoder", OneHotEncoder(drop=None, handle_unknown="ignore")),
    ])
    ordinal_transformer = Pipeline(steps=[
        ("ordinal_imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal_encoder", OrdinalEncoder(categories=ordinal_features_orders)),
    ])
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("nominal", nominal_transformer, nominal_features),
            ("ordinal", ordinal_transformer, ordinal_features),
        ],
        remainder="passthrough",
    )

    model = Pipeline(steps=[
        ("clean_transformer", clean_transformer),
        ("preprocessing", preprocessing),
        ("regressor", regressor),
    ])
    return model

def create_cross_validations(random_states, splits=5) -> dict:
    """Create folds for different seeds"""
    return {
        seed: KFold(n_splits=splits, shuffle=True, random_state=seed)
        for seed in random_states
    }

def evaluate_model(estimator, X, y, *, run_id, cv_seed, cv):
    """Evaluate a model"""
    fold_maes = -cross_val_score(
        estimator,
        X,
        y,
        cv=cv,
        scoring="neg_mean_absolute_error",
        error_score="raise",
        n_jobs=5,
    )

    return pd.DataFrame({
        "run_id": run_id,
        "cv_seed": cv_seed,
        "fold": range(1, len(fold_maes) + 1),
        "mae": fold_maes,
    })

def compare_cv_results(baseline: pd.DataFrame, compare: pd.DataFrame) -> pd.DataFrame:
    """Compare cross validation results"""
    keys = ["cv_seed", "fold"]
    reference = baseline[keys + ["mae"]].rename(columns={"mae": "baseline_mae"})
    comparison = compare.merge(
        reference, on=keys, how="outer", validate="one_to_one", indicator=True
    )

    if not comparison["_merge"].eq("both").all():
        raise ValueError("Baseline and candidate must contain the same CV folds.")

    comparison["mae_change"] = comparison["mae"] - comparison["baseline_mae"]
    return comparison.drop(columns=["_merge", "baseline_mae"])

def tune_parameter(model, X, y, run_id_base, cv_seed, cv, parameter:str, parameter_values, fixed_params=None):
    """Tune the model by changing a parameter value"""

    combined_params = {}
    results = {}
    if fixed_params:
        combined_params = fixed_params.copy()

    for p in parameter_values:
        combined_params[parameter] = p
        candidate = clone(model).set_params(**combined_params)
        results[p] = evaluate_model(candidate, X, y, run_id=f"{run_id_base}_{p}", cv_seed=cv_seed, cv=cv)
        #results[p]["model"] = candidate
    return results

# def compare_tuning_results(baseline_results, tune_results, column_title ="parameter"):
#     """Compare the result from the cross validation runs"""
#     for parameter_value, run in tune_results.items():
#         comparison_result = compare_cv_results(baseline_results, run)
#         comparison_result[column_title] = parameter_value
#         display(comparison_result)
#         print(f"{column_title}:{parameter_value} - Fold Mean Difference (Tune: ${run["mae"].mean():,.4f} - Baseline: ${baseline_results["mae"].mean():,.4f}):  ${comparison_result["mae_change"].mean():,.4f}")

def compare_tuning_results(
    baseline_results,
    tune_results,
    column_title="parameter",
    a_name="Baseline",
    b_name="Candidate",
):
    """Compare matched CV folds. A negative B − A change favors B."""
    baseline_mae = baseline_results["mae"].mean()

    for parameter_value, candidate in tune_results.items():
        comparison = compare_cv_results(baseline_results, candidate)
        comparison[column_title] = parameter_value
        display(comparison)

        candidate_mae = candidate["mae"].mean()
        mae_change = comparison["mae_change"].mean()

        print(f"{column_title}={parameter_value}")
        print(f"{a_name}: ${baseline_mae:,.4f}")
        print(f"{b_name}: ${candidate_mae:,.4f}")
        print(f"Mean MAE change ({b_name} − {a_name}): {mae_change:+,.4f} dollars")

def run_data_shuffles(model:Pipeline | TransformedTargetRegressor, X:pd.DataFrame, y:pd.DataFrame, cross_validations: dict, results: dict, maes: list, params: dict | None, run_id: str,
                      verbose: bool = True) -> Pipeline:
    """Run the data shuffles"""

    candidate = clone(model)
    if params is not None:
        candidate = candidate.set_params(**params)

    for seed, cv in cross_validations.items():
        results[seed] = evaluate_model(candidate, X, y, run_id=f"{run_id}_{seed}", cv_seed=seed, cv=cv)

    for seed, result in results.items():
        mae = result["mae"].mean()
        maes.append(float(mae))
        if verbose:
            display(result)
            print(f"Random State: {seed} | Mean MAE: ${mae:,.4f}")
    if verbose:
        print(f"Mean MAE across all shuffles: ${(sum(maes) / len(maes)):,.4f}")
    return candidate

# def compare_shuffles(shuffle_a_results:dict, shuffle_b_results:dict, a_name:str="Results A", b_name:str="Results B",verbose:bool=True) -> tuple[dict, list] | None:
#     """Compare the results of the shuffles"""
#
#     compare_maes_dict = {}
#     a_maes_list = []
#     b_maes_list = []
#     a_id = ""
#     b_id = ""
#     compare_maes_list = []
#
#     for a, b in zip(shuffle_a_results.values(), shuffle_b_results.values()):
#         merged =a.merge(b, on=["cv_seed","fold"], how="inner", suffixes=("_a", "_b"))
#         merged["mae_change"] = merged["mae_a"] - merged["mae_b"]
#         compare_maes_dict[merged["cv_seed"][0]] = merged
#         a_maes_list.append(merged["mae_a"].mean())
#         b_maes_list.append(merged["mae_b"].mean())
#         compare_maes_list.append(float(merged["mae_change"].mean()))
#         if verbose:
#             display(merged)
#             print(f"{merged["run_id_a"][0]} Mean MAE: ${merged['mae_a'].mean():,.4f}")
#             print(f"{merged["run_id_b"][0]} Mean MAE: ${merged['mae_b'].mean():,.4f}")
#             print(f"Mean MAE Change : ${merged['mae_change'].mean():,.4f}")
#     if verbose:
#         print("\n")
#         print(f"{a_name} Mean MAE across all shuffles: ${sum(a_maes_list)/len(a_maes_list):,.4f}")
#         print(f"{b_name} Mean MAE across all shuffles: ${sum(b_maes_list) / len(b_maes_list):,.4f}")
#         print(f"Mean MAE Change Across All Shuffles: ${(sum(compare_maes_list) / len(compare_maes_list)):,.4f}")
#         return None
#     return compare_maes_dict,compare_maes_list

def compare_shuffles(
    shuffle_a_results: dict,
    shuffle_b_results: dict,
    a_name: str = "Results A",
    b_name: str = "Results B",
    verbose: bool = True,
) -> tuple[dict, list[float]]:
    """Compare matched CV folds. A negative MAE change favors A."""
    if not shuffle_a_results or shuffle_a_results.keys() != shuffle_b_results.keys():
        raise ValueError("Both runs must contain the same nonempty set of CV seeds.")

    comparisons = {}
    mean_changes = []

    for seed, a in shuffle_a_results.items():
        b = shuffle_b_results[seed]
        merged = a.merge(
            b,
            on=["cv_seed", "fold"],
            how="outer",
            suffixes=("_a", "_b"),
            validate="one_to_one",
            indicator=True,
        )

        if merged.empty or not (
            merged["_merge"].eq("both") & merged["cv_seed"].eq(seed)
        ).all():
            raise ValueError(f"CV seed {seed} must have matching fold rows in both runs.")

        merged = merged.drop(columns="_merge")
        merged["mae_change"] = merged["mae_a"] - merged["mae_b"]
        comparisons[seed] = merged
        mean_change = float(merged["mae_change"].mean())
        mean_changes.append(mean_change)

        if verbose:
            display(merged)
            print(f"{a_name} | {merged["run_id_a"][0]} Mean MAE: ${merged['mae_a'].mean():,.4f}")
            print(f"{b_name} | {merged["run_id_b"][0]} Mean MAE: ${merged['mae_b'].mean():,.4f}")
            print(f"Seed {seed} | Mean MAE change ({a_name} − {b_name}): {mean_change:+,.4f}")

    if verbose:
        mean_a = sum(table["mae_a"].mean() for table in comparisons.values()) / len(comparisons)
        mean_b = sum(table["mae_b"].mean() for table in comparisons.values()) / len(comparisons)
        mean_change = sum(mean_changes) / len(mean_changes)
        print(f"\n{a_name} mean MAE across all shuffles: ${mean_a:,.4f}")
        print(f"{b_name} mean MAE across all shuffles: ${mean_b:,.4f}")
        print(f"Mean MAE change ({a_name} − {b_name}): {mean_change:+,.4f} dollars")

    return comparisons, mean_changes

def model_without_feature(model, features):
    """Remove feature from model"""

    candidate = clone(model)
    preprocessor = candidate.named_steps["preprocessing"]

    if isinstance(features, str):
        features = [features]

    # Deduplicate while preserving the requested order.
    dropped_columns = dict.fromkeys(features)
    if not dropped_columns:
        return candidate

    updated_transformers = []

    for name, transformer, columns in preprocessor.transformers:
        if name == "drop_feature":
            # Preserve any removals already applied by this helper.
            dropped_columns.update(dict.fromkeys(columns))
            continue

        keep_indices = [
            i for i, column in enumerate(columns)
            if column not in dropped_columns
        ]
        if not keep_indices:
            continue

        kept_columns = [columns[i] for i in keep_indices]

        if name == "ordinal" and len(kept_columns) != len(columns):
            encoder = transformer.named_steps["ordinal_encoder"]
            if not isinstance(encoder.categories, str):
                encoder.set_params(
                    categories=[encoder.categories[i] for i in keep_indices]
                )

        updated_transformers.append((name, transformer, kept_columns))

    # Keep removed columns out of remainder="passthrough".
    updated_transformers.append(("drop_feature", "drop", list(dropped_columns)))
    preprocessor.set_params(transformers=updated_transformers)
    return candidate

def tune_feature(model, X, y, run_id_base, cross_validations, feature_to_remove:list[Any]):
    """Tune a model without feature"""
    results = {}
    candidate = model_without_feature(model, feature_to_remove)
    for seed, cv in cross_validations.items():
        results[seed] = evaluate_model(candidate, X, y, run_id=f"{run_id_base}_{feature_to_remove}", cv_seed=seed, cv=cv)
    return results

def compare_feature_tuning_results(baseline_results, tune_results, column_title ="parameter", verbose=True) -> list[Any]:
    """Compare tuning results without feature"""
    tune_maes = []

    for bl ,t in zip(baseline_results.values(), tune_results.values()):
    #for parameter_value, run in tune_results.items():
        comparison_result = compare_cv_results(bl, t)
        bl_mae = bl["mae"].mean()
        t_mae = t["mae"].mean()
        comparison_result[column_title] = column_title
        if verbose:
            display(comparison_result)
        mae_change = comparison_result["mae_change"].mean()
        tune_maes.append(float(mae_change))
        if verbose:
            print(f"{column_title} - Fold Mean Difference (Tune: ${t["mae"].mean():,.4f} - Baseline: ${bl["mae"].mean():,.4f}):  ${mae_change:,.4f}")
            print(f"Without {column_title}")
            print(f"Baseline: ${bl_mae:,.4f}")
            print(f"Tune: ${t_mae:,.4f}")
            print(f"Mean MAE change (Tune − Baseline): {mae_change:+,.4f} dollars")
    if verbose:
        print(f"Mean MAE difference across all shuffles: ${(sum(tune_maes) / len(tune_maes)):,.4f}")
    return tune_maes

#Borrowed from https://scikit-learn.org/stable/auto_examples/model_selection/plot_randomized_search.html#sphx-glr-auto-examples-model-selection-plot-randomized-search-py
def report(results, splits, show_splits:bool =True, n_top=3):
    """Report the top parameters for each search strategy."""
    results = pd.DataFrame(results)
    if "iter" in results:
        results = results[results["iter"] == results["iter"].max()]

    for rank, (_, candidate) in enumerate(
            results.nlargest(n_top, "mean_test_score").iterrows(), start=1
    ):
        print(
            "\n"
            f"Model with rank: {rank}\n"
            f"Mean validation score: "
            f"{-candidate['mean_test_score']:.4f} "
            f"(std: {candidate['std_test_score']:.4f})\n"
            f"Parameters: {candidate['params']}\n"
        )
        if show_splits:
            splits_df = pd.DataFrame()
            for split in range(0, splits):
                split_str = "split" + str(split) + "_test_score"
                if split_str in candidate:
                    splits_df["Split " + str(split  + 1)] = pd.Series(-candidate[split_str])

            display(splits_df)

def run_randomized_sweep(
    model: Pipeline,
    cv: dict,
    search_seed: int,
    X: pd.DataFrame,
    y: pd.DataFrame,
    run_id: str,
    param_distributions: list[dict],
    n_iter: int,
    tuning_results: dict,
    *,
    data_label: str,
    n_jobs: int=4,
):
    search = RandomizedSearchCV(
        clone(model),
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=search_seed,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(X, y)

    tuning_results[run_id] = {
        "param_distributions": deepcopy(param_distributions),
        "regressor_params": model.named_steps["regressor"].get_params(),
        "search_seed": search_seed,
        "cv_seed": getattr(cv, "random_state", None),
        "data": data_label,
        "n_iter": n_iter,
        "cv_results": pd.DataFrame(search.cv_results_),
    }
    return search

def run_grid_sweep(
    model: Pipeline,
    cv: KFold,
    X: pd.DataFrame,
    y: pd.Series,
    run_id: str,
    param_grid: dict | list[dict],
    tuning_results: dict,
    *,
    data_label: str,
    n_jobs: int = 4,
) -> GridSearchCV:
    search = GridSearchCV(
        clone(model),
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(X, y)

    tuning_results[run_id] = {
        "param_grid": deepcopy(param_grid),
        "regressor_params": model.named_steps["regressor"].get_params(),
        "cv_seed": getattr(cv, "random_state", None),
        "data": data_label,
        "cv_results": pd.DataFrame(search.cv_results_),
    }
    return search

def make_transformed_target_model(
    model: Pipeline,
   params: dict | None = None,
) -> Pipeline | TransformedTargetRegressor:
    log_model = clone(model)
    if params:
        log_model.set_params(**params)
    return TransformedTargetRegressor(
        regressor=log_model,
        func=np.log1p,
        inverse_func=np.expm1,
    )

def compare_ys(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    best_params: dict,
    cv:KFold,
):
    dollar_model = clone(model).set_params(**best_params)

    # log_model = TransformedTargetRegressor(
    #     regressor=clone(dollar_model),
    #     func=np.log1p,
    #     inverse_func=np.expm1,
    # )
    log_model = make_transformed_target_model(dollar_model, None)

    folds = list(cv.split(X, y))

    dollar_mae = -cross_val_score(
        dollar_model, X, y, cv=folds, scoring="neg_mean_absolute_error"
    )
    log_mae = -cross_val_score(
        log_model, X, y, cv=folds, scoring="neg_mean_absolute_error"
    )

    comparison = pd.DataFrame({
        "fold": range(1, len(folds) + 1),
        "dollar_target_mae": dollar_mae,
        "log_target_mae": log_mae,
        "mae_change": log_mae - dollar_mae,
    })

    display(comparison)
    print(f"Mean MAE change: ${comparison['mae_change'].mean():,.4f}")