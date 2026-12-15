import numpy as np
import pandas as pd
import os

# Load label CSV
f = pd.read_csv('InputData/BuPerAcreAllYears.csv')
f = f.dropna(subset=['County ANSI'])

# Make sure folder exists
folder = 'InputData/70_160_standard'
os.makedirs(folder, exist_ok=True)

# Select some training years (not 2018 or 2019)
train_rows = f[(f['Year'] != 2018) & (f['Year'] != 2019)].head(10)

# Select some test rows (2018 or 2019)
test_rows = f[(f['Year'] == 2018) | (f['Year'] == 2019)].head(3)

def create_tensor(year, state, county):
    filename = f"{int(year)}_x_{int(state)}_{int(county)}.npy"
    tensor = np.random.rand(24, 70, 160, 9).astype('float32')
    np.save(os.path.join(folder, filename), tensor)

# Create training samples
for _, row in train_rows.iterrows():
    create_tensor(row['Year'], row['State ANSI'], row['County ANSI'])

# Create test samples
for _, row in test_rows.iterrows():
    create_tensor(row['Year'], row['State ANSI'], row['County ANSI'])

print("Mock dataset generated.")
print("Total files:", len(os.listdir(folder)))