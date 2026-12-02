import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder
from sklearn.base import clone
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

def create_cross_validations(random_states) -> dict:
    """Create folds for different seeds"""
    return {
        seed: KFold(n_splits=5, shuffle=True, random_state=seed)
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

def compare_tuning_results(baseline_results, tune_results, column_title ="parameter"):
    """Compare the result from the cross validation runs"""
    for parameter_value, run in tune_results.items():
        comparison_result = compare_cv_results(baseline_results, run)
        comparison_result[column_title] = parameter_value
        display(comparison_result)
        print(f"{column_title}:{parameter_value} - Fold Mean Difference (Tune: ${run["mae"].mean():,.4f} - Baseline: ${baseline_results["mae"].mean():,.4f}):  ${comparison_result["mae_change"].mean():,.4f}")