import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from mlflow.models.signature import infer_signature


def train_model(X_train_final, X_test_final, y_train, y_test, **kwargs):
    """
    Train a Random Forest Regressor model with MLflow tracking
    """
    # Start MLflow run
    with mlflow.start_run():
        # using best params from previous section
        default_params = {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': 42
        }
        
        # Update default params with any provided kwargs
        model_params = {**default_params, **kwargs}
        
        # train model using init params
        rf_model = RandomForestRegressor(**model_params)
        rf_model.fit(X_train_final, y_train)
        
        # predict
        y_pred = rf_model.predict(X_test_final)
        
        # calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        # log params
        mlflow.log_params(model_params)
        
        # Log metrics
        metrics = {
            "mse": mse,
            "mae": mae
        }
        
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # Infer model signature
        signature = infer_signature(X_train_final, y_pred)
        
        # Log the model
        _ = mlflow.sklearn.log_model(
            sk_model=rf_model,
            artifact_path="house_price_model_new",
            signature=signature,
            input_example=X_train_final[:5],  # Log first 5 rows as input example
            registered_model_name="house_price_new"
        )
        
        return rf_model, metrics
