
import pickle
with open('../../models/linear_regression.bin', 'rb') as f_in:
    (dv, model) =  pickle.load(f_in)

# df_train['PU_DO'] = df_train['PULocationID'] + '_' + df_train['DOLocationID']
# df_val['PU_DO'] = df_val['PULocationID'] + '_' + df_val['DOLocationID']
print(dv)

def prepare_features(ride):
    features = {}
    features['PU_DO'] = '%s_%s' % (ride['PULocationID'], ride['DOLocationID'])
    features['trip_distance'] = ride['trip_distance']
    return features
                                     
def predict(features):
    X = dv.transform(features)
    preds = model.predict(X)
    return preds
