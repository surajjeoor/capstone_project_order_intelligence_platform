import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch version: {torch.__version__}")
print(f"Device: {device}")

class neural_net_challenger(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout_p=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout_p)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


model = neural_net_challenger(input_dim=len(train_x_raw), hidden_dims=[64, 32]).to(device)
print("\nCustom module model:")
print(model)

# Inspect parameters
for name, param in model.named_parameters():
    print(f"  {name:<30} shape: {param.shape}  trainable: {param.requires_grad}")


# Prepare numerical feature matrices by running feature building and one-hot encoding categorical variables
train_x_feats = build_features(train_x_raw, freq_counts)
test_x_feats  = build_features(test_x_raw, freq_counts)

# Get dummies to convert categorical features to numeric columns
X_train_encoded = pd.get_dummies(train_x_feats, drop_first=True).astype(float)
X_test_encoded  = pd.get_dummies(test_x_feats, drop_first=True).astype(float)

# Ensure both train and test have the exact same columns after dummy encoding
X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0.0)

# Fit scaler and transform to numpy arrays
scaler = StandardScaler().fit(X_train_encoded)
X_train_np = scaler.transform(X_train_encoded)
X_test_np  = scaler.transform(X_test_encoded)

y_train_np = train_y.values.reshape(-1, 1)
y_test_np  = test_y.values.reshape(-1, 1)

# Convert to tensors
X_train = torch.tensor(X_train_np, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train_np, dtype=torch.float32).to(device)
X_test  = torch.tensor(X_test_np,  dtype=torch.float32).to(device)
y_test  = torch.tensor(y_test_np,  dtype=torch.float32).to(device)

# TensorDataset wraps tensors so DataLoader can index them together
train_ds = TensorDataset(X_train, y_train)
test_ds  = TensorDataset(X_test,  y_test)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)

print("DataLoader setup:")
print(f"  Training samples:   {len(train_ds)}")
print(f"  Test samples:       {len(test_ds)}")
print(f"  Batch size:         32")
print(f"  Training batches:   {len(train_loader)}")
print(f"  Test batches:       {len(test_loader)}")

# Inspect one batch
X_batch, y_batch = next(iter(train_loader))
print(f"\n  One batch — X: {X_batch.shape}  y: {y_batch.shape}")

# Prepare numerical feature matrices by running feature building and one-hot encoding categorical variables
train_x_feats = build_features(train_x_raw, freq_counts)
test_x_feats  = build_features(test_x_raw, freq_counts)

# Get dummies to convert categorical features to numeric columns
X_train_encoded = pd.get_dummies(train_x_feats, drop_first=True).astype(float)
X_test_encoded  = pd.get_dummies(test_x_feats, drop_first=True).astype(float)

# Ensure both train and test have the exact same columns after dummy encoding
X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0.0)

# Fit scaler and transform to numpy arrays
scaler = StandardScaler().fit(X_train_encoded)
X_train_np = scaler.transform(X_train_encoded)
X_test_np  = scaler.transform(X_test_encoded)

y_train_np = train_y.values.reshape(-1, 1)
y_test_np  = test_y.values.reshape(-1, 1)

# Convert to tensors
X_train = torch.tensor(X_train_np, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train_np, dtype=torch.float32).to(device)
X_test  = torch.tensor(X_test_np,  dtype=torch.float32).to(device)
y_test  = torch.tensor(y_test_np,  dtype=torch.float32).to(device)

# TensorDataset wraps tensors so DataLoader can index them together
train_ds = TensorDataset(X_train, y_train)
test_ds  = TensorDataset(X_test,  y_test)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)

print("DataLoader setup:")
print(f"  Training samples:   {len(train_ds)}")
print(f"  Test samples:       {len(test_ds)}")
print(f"  Batch size:         32")
print(f"  Training batches:   {len(train_loader)}")
print(f"  Test batches:       {len(test_loader)}")

# Inspect one batch
X_batch, y_batch = next(iter(train_loader))
print(f"\n  One batch — X: {X_batch.shape}  y: {y_batch.shape}")

# Prepare numerical feature matrices by running feature building and one-hot encoding categorical variables
train_x_feats = build_features(train_x_raw, freq_counts)
test_x_feats  = build_features(test_x_raw, freq_counts)

# Get dummies to convert categorical features to numeric columns
X_train_encoded = pd.get_dummies(train_x_feats, drop_first=True).astype(float)
X_test_encoded  = pd.get_dummies(test_x_feats, drop_first=True).astype(float)

# Ensure both train and test have the exact same columns after dummy encoding
X_train_encoded, X_test_encoded = X_train_encoded.align(X_test_encoded, join='left', axis=1, fill_value=0.0)

# Fit scaler and transform to numpy arrays
scaler = StandardScaler().fit(X_train_encoded)
X_train_np = scaler.transform(X_train_encoded)
X_test_np  = scaler.transform(X_test_encoded)

y_train_np = train_y.values.reshape(-1, 1)
y_test_np  = test_y.values.reshape(-1, 1)

# Convert to tensors
X_train = torch.tensor(X_train_np, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train_np, dtype=torch.float32).to(device)
X_test  = torch.tensor(X_test_np,  dtype=torch.float32).to(device)
y_test  = torch.tensor(y_test_np,  dtype=torch.float32).to(device)

# TensorDataset wraps tensors so DataLoader can index them together
train_ds = TensorDataset(X_train, y_train)
test_ds  = TensorDataset(X_test,  y_test)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False)

print("DataLoader setup:")
print(f"  Training samples:   {len(train_ds)}")
print(f"  Test samples:       {len(test_ds)}")
print(f"  Batch size:         32")
print(f"  Training batches:   {len(train_loader)}")
print(f"  Test batches:       {len(test_loader)}")

# Inspect one batch
X_batch, y_batch = next(iter(train_loader))
print(f"\n  One batch — X: {X_batch.shape}  y: {y_batch.shape}")