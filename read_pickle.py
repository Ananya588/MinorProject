import pickle
import numpy as np

data_dict = pickle.load(open('./data.pickle', 'rb'))

print("Keys in data_dict:", data_dict.keys())

print("Type of data_dict['data']:", type(data_dict['data']))

print("First element of data_dict['label']:", data_dict['labels'][45])
print("First element of data_dict['data']:", data_dict['data'][6])

if isinstance(data_dict['data'], np.ndarray):
    print("Shape of data_dict['data']:", data_dict['data'].shape)
else:
    print("Shape of data_dict['data']:", np.shape(data_dict['data']))