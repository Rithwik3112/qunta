from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

class XGBoostModel:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.best_params = None

    def fit(self, X_train, y_train, tune=True):
        if tune:
            param_grid = {
                'max_depth': [3, 5, 7],
                'n_estimators': [100, 200, 500],
                'reg_lambda': [0.1, 1, 10]
            }
            xgb = XGBClassifier(random_state=self.random_state, use_label_encoder=False, eval_metric='logloss')
            grid = GridSearchCV(xgb, param_grid, cv=3, scoring='f1')
            grid.fit(X_train, y_train)
            self.model = grid.best_estimator_
            self.best_params = grid.best_params_
        else:
            # Defaults if not tuning
            self.model = XGBClassifier(
                max_depth=5, 
                n_estimators=200, 
                reg_lambda=1.0, 
                random_state=self.random_state, 
                use_label_encoder=False, 
                eval_metric='logloss'
            )
            self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
