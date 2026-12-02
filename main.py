
print(X_train.head())

rows_with_missing_values = X_train.isnull().sum()