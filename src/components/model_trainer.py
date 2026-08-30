import os
import sys
from dataclasses import  dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble  import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object
from src.utils import evaluate_models
@dataclass
class ModelTrainerConfig:
    trained_model_path=os.path.join('artifact',"model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=ModelTrainerConfig()

    def initiate_model_trainer(self,train_array,test_array):
        try:
            logging.info("split training and test input data")
            X_train,X_test,y_train,y_test=(
                train_array[:,:-1],
                test_array[:,:-1],
                train_array[:,-1],
                test_array[:,-1]
            )
            models = {
                 "Gradient Boosting":GradientBoostingRegressor(),
                 "Linear Regression": LinearRegression(),
                 "K-Neighbour Regression": KNeighborsRegressor(),
                 "Decision Tree": DecisionTreeRegressor(),
                 "Random Forest Regressor": RandomForestRegressor(),
                 "XGBRegressor": XGBRegressor(),
                 "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                 "Adaboost Regressor": AdaBoostRegressor()
            }
            params = {
                "Decision Tree": {
                    'criterion': ['squared_error', 'absolute_error', 'poisson']
                },
                "Random Forest Regressor": {
                    'n_estimators': [8, 16, 32, 64, 128, 256],
                    'max_features': ['sqrt', 'log2', None],
                },
                "Gradient Boosting":{
                    'learning_rate':[.1,.01,.05,.001],
                    'subsample':[0.6,.7,.75,.8,.85,.9],
                    'n_estimators': [8, 16, 32, 64, 128, 256]
                },
                "Linear Regression":{},
                "K-Neighbour Regression":{
                    'n_neighbors':[5,7,9,11]
                },
                "XGBRegressor":{
                   'n_estimators': [8, 16, 32, 64, 128, 256],
                   'learning_rate':[.1,.01,.05,.001]
                },
                "CatBoosting Regressor":{
                    'depth':[6,8,10],
                    'learning_rate':[.1,.01,.05,.001],
                    'iterations':[30,50,100]
                },
                "Adaboost Regressor":{
                     'learning_rate':[.1,.01,.05,.001],
                     'n_estimators': [8, 16, 32, 64, 128, 256]
                }
            }
            model_report: dict = evaluate_models(
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                models=models,
                params=params,
            )

            best_model_score=max(sorted(model_report.values()))

            best_model_name=list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]

            best_model=models[best_model_name]

            if best_model_score<0.6:
                raise CustomException("No best model found")

            logging.info("best found model on both training and testing")

            save_object(
                file_path=self.model_trainer_config.trained_model_path,
                obj=best_model
            )

            predicted=best_model.predict(X_test)

            score = r2_score(y_test, predicted)
            return score


        except Exception as e:
            raise CustomException(e,sys)
