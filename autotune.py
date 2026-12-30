import pandas as pd
from copy import deepcopy
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV
from itertools import chain, combinations
import scipy.stats as stats

test = {
        "regressor__max_depth": stats.randint(2, 10),
        "regressor__subsample": stats.uniform(loc=.3, scale=.7),
        "regressor__min_child_weight": stats.uniform(loc=1, scale=10),
        # "regressor__colsample_bytree": stats.uniform(loc=.4, scale=.6),
        # "regressor__colsample_bynode": stats.uniform(loc=.4, scale=.6),
        # "regressor__colsample_bylevel": stats.uniform(loc=.4, scale=.6),
        # "regressor__reg_lambda": stats.uniform(loc=.5, scale=5),
        # "regressor__max_leaves": stats.randint(0, 32),
        # "regressor__max_bin": stats.randint(40, 400),
        # "regressor__max_cat_to_onehot": stats.randint(1, 50),
    }


def autotune(
    model: Pipeline,
    base_parameters: list[dict],
    parameters_to_tune: dict | None,
    X: pd.DataFrame,
    y: pd.Series,
    cv: dict,
    search_seed: int,
    n_iter: int,
    n_jobs: int=4,
    verbose: bool=False
) -> list[dict]  | None:
    if parameters_to_tune is None:
        return None
    tuning_results = []
    best_mae = 999999999
    best_params = {}
    candidate = clone(model)
    parameter_combinations = list(
        chain.from_iterable(
            combinations(parameters_to_tune.keys(), r) for r in
            range(1, len(parameters_to_tune.keys()) + 1)
        ),
    )
    tuning_list = []
    for t in parameter_combinations:
        parameter_dictionary = {}
        for p in t:
            parameter_dictionary[p] = parameters_to_tune[p]
            tuning_list.append(parameter_dictionary)
    for base_config in base_parameters:
        for config in tuning_list:
            run_config = base_config | config
            if verbose:
                print(f"Tuning: {run_config}")

            search = RandomizedSearchCV(
                candidate,
                param_distributions=run_config,
                n_iter=n_iter,
                scoring="neg_mean_absolute_error",
                cv=cv,
                random_state=search_seed,
                n_jobs=n_jobs,
                error_score="raise",
            )
            search.fit(X, y)
            if verbose:
                print(f"Score: {-search.best_score_}")
            if -search.best_score_ < best_mae:
                best_mae = -search.best_score_
                best_params = search.best_params_
                if verbose:
                    print(f"Best Score: {best_mae}")
                    print(f"Best Parameters: {best_params}")

            tuning_results.append ({
                "score": -search.best_score_,
                "param_distributions": deepcopy(run_config),
                "regressor_params": model.named_steps["regressor"].get_params(),
                "search_seed": search_seed,
                "cv_seed": getattr(cv, "random_state", None),
                "n_iter": n_iter,
                "cv_results": pd.DataFrame(search.cv_results_),

            })
    if verbose:
        print(f"Best Score: {best_mae}")
        print(f"Best Parameters: {best_params}")
    return tuning_results

base = {'regressor__learning_rate': [0.03], 'regressor__n_estimators': [1500, 2000, 2500, 3000, 3500]}, {'regressor__learning_rate': [0.01], 'regressor__n_estimators': [2000, 2500, 3000, 3500, 4000]}, {'regressor__learning_rate': [0.005], 'regressor__n_estimators': [3000, 3500, 4000, 4500, 5000]}

