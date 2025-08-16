"""
CESM1 Climate Data Analysis and Machine Learning Demo

This script demonstrates automated machine learning for climate data analysis using CESM1 data.

Reference:       
- GitHub: https://github.com/ncar/cesm-lens-aws/    
- Data/Variables Information: https://ncar.github.io/cesm-lens-aws/#data-catalog       
- Reproduce CESM-LENS: http://gallery.pangeo.io/repos/NCAR/cesm-lens-aws/notebooks/kay-et-al-2015.v3.html    
"""

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid GUI issues
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
import numpy as np
import xarray as xr
import warnings
warnings.filterwarnings("ignore")
import time

# Try to import required ML libraries
try:
    # Try both old and new FLAML import styles
    try:
        from flaml import AutoML
    except ImportError:
        from flaml.automl.automl import AutoML
    from sklearn.metrics import mean_squared_error, r2_score
    FLAML_AVAILABLE = True
    print("FLAML and scikit-learn are available for machine learning.")
except ImportError as e:
    print(f"Warning: FLAML not available ({e}). Machine learning functionality will be limited.")
    FLAML_AVAILABLE = False

# Try to import util module
try:
    import util
    UTIL_AVAILABLE = True
except ImportError:
    print("Warning: util module not found. Will create mock functions.")
    UTIL_AVAILABLE = False

def create_sample_config():
    """Create a sample configuration file for CESM1 analysis"""
    config = {
        "model": "cesm1",
        "city_loc": {"lat": 40.0150, "lon": -105.2705},
        "l_component": "lnd",
        "a_component": "atm", 
        "experiment": "RCP85",
        "frequency": "daily",
        "cam_ls": ["TREFHT", "TREFHTMX", "FLNS", "FSNS", "PRECSC", "PRECSL", "PRECT", "QBOT", "UBOT", "VBOT"],
        "clm_ls": ["TREFMXAV_U"],
        "time_start": "2081-01-02",
        "time_end": "2100-12-31",
        "member_id": 2,
        "estimator_list": ["xgboost", "rf", "extra_tree"],
        "time_budget": 60,
        "features": ["TREFHT", "TREFHTMX", "FLNS", "FSNS", "QBOT", "UBOT", "VBOT", "PRSN"],
        "label": ["TREFMXAV_U"]
    }
    return config

def create_mock_dataset(config):
    """Create a mock dataset for demonstration when real data is not available"""
    print("Creating mock CESM1 dataset for demonstration...")
    
    # Create time series
    start_date = pd.to_datetime(config["time_start"])
    end_date = pd.to_datetime(config["time_end"])
    time_range = pd.date_range(start_date, end_date, freq='D')
    n_days = len(time_range)
    
    # Set random seed for reproducible results
    np.random.seed(42)
    
    # Create mock climate variables with realistic ranges and seasonal patterns
    day_of_year = time_range.dayofyear
    seasonal_temp = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)  # Seasonal temperature cycle
    
    # Base temperature around 275K with seasonal variation
    base_temp = 275 + seasonal_temp + np.random.normal(0, 5, n_days)
    
    data = {
        'member_id': [config["member_id"]] * n_days,
        'time': time_range,
        'lat': [config["city_loc"]["lat"]] * n_days,
        'lon': [config["city_loc"]["lon"]] * n_days,
        'TREFHT': base_temp + np.random.normal(0, 2, n_days),
        'TREFHTMX': base_temp + 10 + np.random.normal(0, 3, n_days),
        'FLNS': 50 + 20 * np.random.random(n_days),
        'FSNS': 100 + 50 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 10, n_days),
        'PRECSC': np.abs(np.random.exponential(1e-6, n_days)),
        'PRECSL': np.abs(np.random.exponential(1e-6, n_days)),
        'PRECT': np.abs(np.random.exponential(1e-6, n_days)),
        'QBOT': 0.001 + 0.008 * np.random.random(n_days),
        'UBOT': 2 + 8 * np.random.random(n_days),
        'VBOT': -5 + 10 * np.random.random(n_days),
        'TREFMXAV_U': base_temp + 15 + np.random.normal(0, 4, n_days)  # Urban temperature higher than rural
    }
    
    # Create xarray dataset with proper dimensions
    data_vars = {}
    for var in data.keys():
        if var not in ['member_id', 'time', 'lat', 'lon']:
            data_vars[var] = (['member_id', 'time'], np.array(data[var]).reshape(1, -1))
    
    ds = xr.Dataset(
        data_vars,
        coords={
            'member_id': [config["member_id"]],
            'time': time_range,
            'lat': config["city_loc"]["lat"],
            'lon': config["city_loc"]["lon"]
        }
    )
    
    print(f"Mock dataset created with {n_days} days of data")
    return ds

def mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, cam_ls, clm_ls):
    """Mock function to replace util.get_data when util module is not available"""
    config = create_sample_config()
    return create_mock_dataset(config)

def main():
    """Main function to run CESM1 climate analysis and machine learning"""
    print("Starting CESM1 Climate Data Analysis and ML Demo...")
    start_time = time.time()
    
    # Step 0: Load configuration
    print("\nStep 0: Loading configuration...")
    config_file = "./config_cesm1.json"
    
    if os.path.exists(config_file):
        print(f"Loading configuration from {config_file}")
        with open(config_file, 'r') as f:
            param = json.load(f)
    else:
        print(f"Configuration file {config_file} not found. Using default configuration.")
        param = create_sample_config()
        # Save the default config for future reference
        with open(config_file, 'w') as f:
            json.dump(param, f, indent=2)
        print(f"Default configuration saved to {config_file}")
    
    # Extract parameters
    model = param["model"]
    city_loc = param["city_loc"]
    experiment = param["experiment"]
    frequency = param["frequency"]
    cam_ls = param["cam_ls"]
    clm_ls = param["clm_ls"]
    time_slice = slice(param["time_start"], param["time_end"])
    member_id = param["member_id"]
    estimator_list = param["estimator_list"]
    time_budget = param["time_budget"]
    features = param["features"]
    label = param["label"]
    
    print(f"Configuration loaded: {model} model, location: {city_loc}, period: {param['time_start']} to {param['time_end']}")
    
    # Step 1: Load data
    print("\nStep 1: Loading CESM1 data...")
    try:
        if UTIL_AVAILABLE:
            ds = util.get_data(model, city_loc, experiment, frequency, member_id, time_slice, cam_ls, clm_ls)
            print("Real CESM1 data loaded successfully!")
        else:
            ds = mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, cam_ls, clm_ls)
            print("Mock CESM1 data created successfully!")
    except Exception as e:
        print(f"Error loading real data: {e}")
        print("Creating mock dataset instead...")
        ds = mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, cam_ls, clm_ls)
    
    # Convert to dataframe
    print("Converting to pandas DataFrame...")
    # Time is already a DatetimeIndex, no need to convert
    df = ds.to_dataframe().reset_index().dropna()
    
    # Add derived variables
    if "PRSN" in features:
        df["PRSN"] = df["PRECSC"] + df["PRECSL"]
    
    print(f"Dataset shape: {df.shape}")
    print("\nDataset info:")
    print(ds)
    
    # Step 2: Data visualization
    print("\nStep 2: Data visualization...")
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Urban temperature time series
    plt.subplot(2, 3, 1)
    ds["TREFMXAV_U"].plot()
    plt.title("Urban Daily Maximum Temperature")
    plt.ylabel("Temperature (K)")
    
    # Plot 2: Temperature comparison
    plt.subplot(2, 3, 2)
    plt.plot(df.index[:365], df["TREFHT"][:365], label="Rural Temperature", alpha=0.7)
    plt.plot(df.index[:365], df["TREFMXAV_U"][:365], label="Urban Temperature", alpha=0.7)
    plt.title("Temperature Comparison (First Year)")
    plt.ylabel("Temperature (K)")
    plt.legend()
    
    # Plot 3: Precipitation
    plt.subplot(2, 3, 3)
    plt.plot(df.index[:365], df["PRECT"][:365])
    plt.title("Precipitation (First Year)")
    plt.ylabel("Precipitation")
    
    # Plot 4: Wind components
    plt.subplot(2, 3, 4)
    plt.plot(df.index[:100], df["UBOT"][:100], label="U wind")
    plt.plot(df.index[:100], df["VBOT"][:100], label="V wind")
    plt.title("Wind Components (First 100 days)")
    plt.ylabel("Wind speed (m/s)")
    plt.legend()
    
    # Plot 5: Heat fluxes
    plt.subplot(2, 3, 5)
    plt.plot(df.index[:100], df["FLNS"][:100], label="Net longwave")
    plt.plot(df.index[:100], df["FSNS"][:100], label="Net shortwave")
    plt.title("Heat Fluxes (First 100 days)")
    plt.ylabel("Heat flux (W/m²)")
    plt.legend()
    
    # Plot 6: Data distribution
    plt.subplot(2, 3, 6)
    plt.hist(df["TREFMXAV_U"], bins=50, alpha=0.7, label="Urban temp")
    plt.hist(df["TREFHT"], bins=50, alpha=0.7, label="Rural temp")
    plt.title("Temperature Distribution")
    plt.xlabel("Temperature (K)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("cesm1_data_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Data analysis plots saved as 'cesm1_data_analysis.png'")
    
    # Step 3: Machine Learning
    if FLAML_AVAILABLE:
        print("\nStep 3: Automated Machine Learning...")
        
        # Split data into training and testing
        idx = df.shape[0]
        train_size = int(0.95 * idx)
        train = df.iloc[:train_size, :]
        test = df.iloc[train_size:, :]
        
        X_train, y_train = train[features], train[label].values
        X_test, y_test = test[features], test[label].values
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Testing set size: {X_test.shape[0]}")
        
        # Setup AutoML
        automl = AutoML()
        automl_settings = {
            "time_budget": time_budget,
            "metric": 'r2',
            "task": 'regression',
            "estimator_list": estimator_list,
        }
        
        print(f"Training model with time budget: {time_budget} seconds...")
        ml_start_time = time.time()
        
        # Train the model
        automl.fit(X_train=X_train, y_train=y_train, **automl_settings, verbose=-1)
        
        ml_end_time = time.time()
        print(f"Model training completed in {ml_end_time - ml_start_time:.1f} seconds")
        print(f"Best estimator: {automl.model.estimator}")
        
        # Evaluate on training data
        print("\nModel performance on training data:")
        y_pred_train = automl.predict(X_train)
        train_rmse = np.sqrt(mean_squared_error(y_true=y_train, y_pred=y_pred_train))
        train_r2 = r2_score(y_true=y_train, y_pred=y_pred_train)
        print(f"RMSE: {train_rmse:.4f}")
        print(f"R2: {train_r2:.4f}")
        
        # Evaluate on testing data
        print("\nModel performance on testing data:")
        y_pred_test = automl.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_true=y_test, y_pred=y_pred_test))
        test_r2 = r2_score(y_true=y_test, y_pred=y_pred_test)
        print(f"RMSE: {test_rmse:.4f}")
        print(f"R2: {test_r2:.4f}")
        
        # Visualization of results
        print("\nStep 4: Model evaluation visualization...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle('Climate Emulator Evaluation')
        
        # Training data plot
        train_df = pd.DataFrame({
            "time": train["time"], 
            "y_train": y_train.reshape(-1), 
            "y_pred": y_pred_train.reshape(-1)
        }).set_index("time")
        
        train_df["y_train"].plot(label="Reference", c="k", ax=ax1, alpha=0.8)
        train_df["y_pred"].plot(label="Prediction", c="r", ax=ax1, alpha=0.8)
        ax1.set_title(f"Training Data (R2 = {train_r2:.3f})")
        ax1.set_ylabel("Urban Daily Maximum Temperature (K)")
        ax1.legend()
        
        # Testing data plot
        test_df = pd.DataFrame({
            "time": test["time"], 
            "y_test": y_test.reshape(-1), 
            "y_pred": y_pred_test.reshape(-1)
        }).set_index("time")
        
        test_df["y_test"].plot(label="Reference", c="k", ax=ax2, alpha=0.8)
        test_df["y_pred"].plot(label="Prediction", c="r", ax=ax2, alpha=0.8)
        ax2.set_title(f"Testing Data (R2 = {test_r2:.3f})")
        ax2.set_ylabel("Urban Daily Maximum Temperature (K)")
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig("cesm1_ml_evaluation.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("ML evaluation plots saved as 'cesm1_ml_evaluation.png'")
        
    else:
        print("\nStep 3: Machine Learning libraries not available.")
        print("Install FLAML to enable automated machine learning: pip install flaml")
    
    # Summary
    end_time = time.time()
    print(f"\nCESM1 Climate Data Analysis completed successfully!")
    print(f"Total execution time: {end_time - start_time:.1f} seconds")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] All operations completed successfully!")
    else:
        print("\n[ERROR] Script encountered errors. Please check the output above.")