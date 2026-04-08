### Predict the battery degradation
import numpy as np
import xgboost as xgb

class Predict(object):
    """
    Predict class for battery degradation forecasting (9.108 Wh)
    """
    def __init__(self, quantiles=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95], file_name='xgb_model_q'):
        """
        Initiation
        The list quantiles should be sorted
        """
        self.quantiles = quantiles
        self.models = {}
        for q in quantiles:
            self.models[q] = xgb.Booster()
            self.models[q].load_model('data/trained/' + file_name + str(q) + '.json')

    def predict_quantiles(self, X):
        """
        Predict quantiles considering ordering
        Every row of X is a sample
        """
        num_samples = X.shape[0]
        data = xgb.DMatrix(X)
        preds_origin = np.zeros((num_samples, len(self.quantiles)))
        for index, q in enumerate(self.quantiles):
            preds_origin[:, index] = self.models[q].predict(data)
        preds_sorted = np.sort(preds_origin, axis=1)

        preds = {}
        for index, q in enumerate(self.quantiles):
            preds[q] = preds_sorted[:, index]
            
        return preds
    
    def get_model(self, q):
        """
        Get model by quantile
        """
        return self.models[q]
    
    def get_quantile(self):
        """
        Get the list of quantiles
        """
        return self.quantiles
    