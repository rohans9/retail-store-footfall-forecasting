import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Load the dataset (adjust path if needed)
df = pd.read_csv('storewise_daily.csv')

# User input: store_id to visualize
STORE_ID = 'LKST4745'  # <-- Change this to the desired store

# Filter for the specific store
df_store = df[df['store_code'] == STORE_ID].copy()
df_store['footfall'] = df_store['footfall'].fillna(0)  # Forward-fill missing dates if any 
# Ensure date is datetime and sort
if 'date' in df_store.columns:
    df_store['date'] = pd.to_datetime(df_store['date'])
    df_store = df_store.sort_values('date')
else:
    raise ValueError('No date column found in the data.')

# Set date as index
df_store.set_index('date', inplace=True)

# Choose the target column (adjust as needed)
target_col = 'footfall'  # Change if you want to visualize a different metric

# Plot the time series
# df_store[target_col].plot(title=f"Store {STORE_ID} - {target_col} Time Series", figsize=(12, 4))
# plt.xlabel('Date')
# plt.ylabel(target_col)
# plt.tight_layout()
# plt.show()

# Decompose the time series (additive or multiplicative)
decomposition = seasonal_decompose(df_store[target_col], model='additive', period=7)
fig = decomposition.plot()
fig.suptitle(f"Seasonal Decomposition for Store {STORE_ID}")
plt.tight_layout()
plt.show()
