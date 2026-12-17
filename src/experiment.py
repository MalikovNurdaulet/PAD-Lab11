"""ЛР9. Воспроизводимый эксперимент: конфиг -> модель -> метрики -> артефакты.""" 
import json 
import sys 
import time 
from pathlib import Path 
  
import joblib 
import pandas as pd 
import yaml 
from sklearn.compose import make_column_transformer 
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor 
from sklearn.impute import SimpleImputer 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error 
from sklearn.model_selection import cross_val_score, train_test_split 
from sklearn.pipeline import make_pipeline 
from sklearn.preprocessing import OneHotEncoder, StandardScaler 
from sklearn.tree import DecisionTreeRegressor 
  
  
class DataLoader: 
    """Загружает данные и делит их на обучающую и тестовую выборки.""" 
  
    NUM_COLS = ["rooms", "area_raw", "floor", "floors", "year"] 
    CAT_COLS = ["district", "furniture"] 
    def __init__(self, path, test_size=0.25, random_state=42): 
        self.path = path 
        self.test_size = test_size 
        self.random_state = random_state 
  
    def split(self): 
        df = pd.read_csv(self.path) 
        X = df[self.NUM_COLS + self.CAT_COLS] 
        return train_test_split(X, df["price"], test_size=self.test_size, 
                                random_state=self.random_state) 
class ModelFactory: 
    """Собирает Pipeline: предобработка + модель по имени из конфига.""" 
  
    MODELS = { 
        "linear": LinearRegression, 
        "tree": DecisionTreeRegressor, 
        "forest": RandomForestRegressor, 
        "boosting": GradientBoostingRegressor, 
    } 
  
    @classmethod 
    def build(cls, name, params): 
        scale = name == "linear"            # деревьям нормировка не нужна 
        num_steps = [SimpleImputer(strategy="median", add_indicator=True)] 
        if scale: 
            num_steps.append(StandardScaler()) 
        prep = make_column_transformer( 
            (make_pipeline(*num_steps), DataLoader.NUM_COLS), 
            (make_pipeline(SimpleImputer(strategy="most_frequent"), 
                           OneHotEncoder(handle_unknown="ignore")), 
             DataLoader.CAT_COLS)) 
        return make_pipeline(prep, cls.MODELS[name](**params)) 
  
  
class Experiment: 
    """Один эксперимент, полностью описанный YAML-файлом.""" 
  
    def __init__(self, config_path): 
        self.config_path = Path(config_path) 
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) 
        self.name = self.config["name"] 
        self.model = None 
        self.metrics = {} 
  
    def run(self): 
        data = DataLoader(**self.config["data"]) 
        X_train, X_test, y_train, y_test = data.split() 
        self.model = ModelFactory.build(self.config["model"], 
                                        self.config.get("params", {})) 
        start = time.perf_counter() 
        cv = cross_val_score(self.model, X_train, y_train, cv=5, scoring="r2") 
        self.model.fit(X_train, y_train) 
        pred = self.model.predict(X_test) 
        self.metrics = { 
            "name": self.name, 
            "model": self.config["model"], 
            "params": self.config.get("params", {}), 
            "r2_cv": round(float(cv.mean()), 3), 
            "r2_test": round(float(self.model.score(X_test, y_test)), 3), 
            "mae_test": round(float(mean_absolute_error(y_test, pred))), 
            "seconds": round(time.perf_counter() - start, 1), 
        } 
        return self 
    
    def save(self, models_dir="models", reports_dir="reports"): 
        Path(models_dir).mkdir(exist_ok=True) 
        Path(reports_dir).mkdir(exist_ok=True) 
        joblib.dump(self.model, Path(models_dir) / f"{self.name}.joblib") 
        report = Path(reports_dir) / f"{self.name}.json" 
        report.write_text(json.dumps(self.metrics, ensure_ascii=False, indent=2), 
                          encoding="utf-8") 
        return self
  
if __name__ == "__main__":
    for path in sys.argv[1:]: 
        exp = Experiment(path).run().save() 
        m = exp.metrics 
        print(f"{m['name']:<9} R2_cv={m['r2_cv']}  R2_test={m['r2_test']}  MAE={m['mae_test']}")