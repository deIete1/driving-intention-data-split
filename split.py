import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Read the processed dataset
data = pd.read_csv('classified_data_intention.csv')

# Select required feature columns
features = ['id', 'xVelocity', 'THW', 'density', 'ds', 'fsm']

# Define time steps
time_steps = 30

# Define prediction time steps
pre_steps = 1

# Initialize empty lists for storing time series data
X = []
y = []

# Initialize empty list for storing driving style feature values
driving_style_features = []

# Iterate through the dataset to segment time series
for id_num in data['id'].unique():
    id_data = data[data['id'] == id_num]
    if len(id_data) >= time_steps + pre_steps:  # Add condition check
        for i in range(len(id_data) - time_steps - pre_steps):
            X.append(id_data[features].iloc[i:i+time_steps].values)  # Keep 2D array
            y.append(id_data['class'].iloc[i+time_steps:i+time_steps+pre_steps].values)  # Generate corresponding y

# Convert lists to 3D tensors
X = np.array(X)
y = np.array(y)

# Reshape to 3D tensor
X = X.reshape(X.shape[0], X.shape[1], len(features))

# Split dataset based on id
id_values = np.unique(X[:, 0, 0])  # Use first feature as id value
train_ids, test_ids = train_test_split(id_values, test_size=0.2, random_state=42)
train_ids, val_ids = train_test_split(train_ids, test_size=0.2, random_state=42)

# Select data based on id
train_data = X[np.isin(X[:, 0, 0], train_ids)]
val_data = X[np.isin(X[:, 0, 0], val_ids)]
test_data = X[np.isin(X[:, 0, 0], test_ids)]

# Extract features and labels
X_train = train_data[:, :, 1:6]
y_train = y[np.isin(X[:, 0, 0], train_ids)]

X_val = val_data[:, :, 1:6]
y_val = y[np.isin(X[:, 0, 0], val_ids)]

X_test = test_data[:, :, 1:6]
y_test = y[np.isin(X[:, 0, 0], test_ids)]

# Convert target values to integer type
y_train = torch.LongTensor(y_train)
y_val = torch.LongTensor(y_val)
y_test = torch.LongTensor(y_test)

# Convert numpy arrays to PyTorch tensors
X_train_tensor = torch.tensor(X_train).float()
X_val_tensor = torch.tensor(X_val).float()
X_test_tensor = torch.tensor(X_test).float()

# Create dataset objects for training, validation, and testing sets
train_dataset = TensorDataset(X_train_tensor, y_train)
val_dataset = TensorDataset(X_val_tensor, y_val)
test_dataset = TensorDataset(X_test_tensor, y_test)

# Create data loaders
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)