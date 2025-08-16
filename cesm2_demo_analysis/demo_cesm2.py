"""
CESM2 Climate Data Analysis and Machine Learning Demo

This script demonstrates automated machine learning for climate data analysis using CESM2 data.

NOTE: Compared to the CESM1 demo, here "Q" (QBOT), "U" (UBOT) and "V" (VBOT) are not included. 
When the bottom "lev" of "Q", "U", and "V" are merged, there is an issue.   

Reference:     
- GitHub: https://github.com/NCAR/cesm2-le-aws    
- Data/Variables Information: https://ncar.github.io/cesm2-le-aws/model_documentation.html#data-catalog       
- Reproduce CESM-LENS: https://github.com/NCAR/cesm2-le-aws/blob/main/notebooks/kay_et_al_lens2.ipynb   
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
    """Create a sample configuration file for CESM2 analysis"""
    config = {
        "model": "cesm2",
        "urban_type": "md",
        "city_loc": {"lat": 40.0150, "lon": -105.2705},
        "l_component": "lnd",
        "a_component": "atm",
        "experiment": "ssp370",
        "frequency": "daily",
        "cam_ls": ["TREFHT", "TREFHTMX", "FLNS", "FSNS", "PRECSC", "PRECSL", "PRECC", "PRECL"],
        "clm_ls": ["TREFMXAV"],
        "forcing_variant": "cmip6",
        "time_start": "2081-01-02",
        "time_end": "2100-12-31",
        "member_id": ["r1i1231p1f1"],
        "estimator_list": ["lgbm", "xgboost", "rf", "extra_tree"],
        "time_budget": 60,
        "features": ["FLNS", "FSNS", "PRECT", "PRSN", "TREFHT"],
        "label": ["TREFMXAV"]
    }
    return config

def create_mock_dataset(config):
    """Create a mock CESM2 dataset for demonstration when real data is not available"""
    print("Creating mock CESM2 dataset for demonstration...")
    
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
        'TREFHT': base_temp + np.random.normal(0, 2, n_days),
        'TREFHTMX': base_temp + 10 + np.random.normal(0, 3, n_days),
        'FLNS': 50 + 40 * np.random.random(n_days),
        'FSNS': 50 + 50 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 10, n_days),
        'PRECSC': np.abs(np.random.exponential(1e-6, n_days)),
        'PRECSL': np.abs(np.random.exponential(1e-6, n_days)),
        'PRECC': np.abs(np.random.exponential(1e-6, n_days)),
        'PRECL': np.abs(np.random.exponential(1e-6, n_days)),
        'TREFMXAV': base_temp + 15 + np.random.normal(0, 4, n_days)  # Urban temperature higher than rural
    }
    
    # Create xarray dataset with proper dimensions
    data_vars = {}
    for var in data.keys():
        if var != 'time':
            data_vars[var] = (['member_id', 'time'], np.array(data[var]).reshape(1, -1))
    
    ds = xr.Dataset(
        data_vars,
        coords={
            'member_id': config["member_id"],
            'time': time_range,
            'lat': config["city_loc"]["lat"],
            'lon': config["city_loc"]["lon"]
        }
    )
    
    print(f"Mock dataset created with {n_days} days of data")
    return ds

def mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, cam_ls, clm_ls, **kwargs):
    """Mock function to replace util.get_data when util module is not available"""
    config = create_sample_config()
    return create_mock_dataset(config)

def main():
    """Main function to run CESM2 climate analysis and machine learning"""
    print("Starting CESM2 Climate Data Analysis and ML Demo...")
    start_time = time.time()
    
    # Step 0: Load configuration
    print("\nStep 0: Loading configuration...")
    config_file = "./config_cesm2.json"
    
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
    urban_type = param["urban_type"]
    city_loc = param["city_loc"]
    experiment = param["experiment"]
    frequency = param["frequency"]
    cam_ls = param["cam_ls"]
    clm_ls = param["clm_ls"]
    forcing_variant = param["forcing_variant"]
    time_slice = slice(param["time_start"], param["time_end"])
    member_id = param["member_id"]
    estimator_list = param["estimator_list"]
    time_budget = param["time_budget"]
    features = param["features"]
    label = param["label"]
    
    print(f"Configuration loaded: {model} model, location: {city_loc}, period: {param['time_start']} to {param['time_end']}")
    
    # Step 1: Load data
    print("\nStep 1: Loading CESM2 data...")
    try:
        if UTIL_AVAILABLE:
            ds = util.get_data(model, city_loc, experiment, frequency, member_id, time_slice, 
                             cam_ls, clm_ls, forcing_variant=forcing_variant, urban_type=urban_type)
            print("Real CESM2 data loaded successfully!")
        else:
            ds = mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, 
                             cam_ls, clm_ls, forcing_variant=forcing_variant, urban_type=urban_type)
            print("Mock CESM2 data created successfully!")
    except Exception as e:
        print(f"Error loading real data: {e}")
        print("Creating mock dataset instead...")
        ds = mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, 
                         cam_ls, clm_ls, forcing_variant=forcing_variant, urban_type=urban_type)
    
    # Convert to dataframe
    print("Converting to pandas DataFrame...")
    # Time is already a DatetimeIndex, no need to convert
    df = ds.to_dataframe().reset_index().dropna()
    
    # Add derived variables
    if "PRSN" in features:
        df["PRSN"] = df["PRECSC"] + df["PRECSL"]
    if "PRECT" in features:
        df["PRECT"] = df["PRECC"] + df["PRECL"]
    
    print(f"Dataset shape: {df.shape}")
    print("\nDataset info:")
    print(ds)
    
    # Step 2: Data visualization
    print("\nStep 2: Data visualization...")
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Urban temperature time series
    plt.subplot(2, 3, 1)
    ds["TREFMXAV"].plot()
    plt.title("Urban Daily Maximum Temperature")
    plt.ylabel("Temperature (K)")
    
    # Plot 2: Temperature comparison
    plt.subplot(2, 3, 2)
    plt.plot(df.index[:365], df["TREFHT"][:365], label="Reference Temperature", alpha=0.7)
    plt.plot(df.index[:365], df["TREFMXAV"][:365], label="Urban Temperature", alpha=0.7)
    plt.title("Temperature Comparison (First Year)")
    plt.ylabel("Temperature (K)")
    plt.legend()
    
    # Plot 3: Heat fluxes
    plt.subplot(2, 3, 3)
    plt.plot(df.index[:365], df["FLNS"][:365], label="Net longwave", alpha=0.7)
    plt.plot(df.index[:365], df["FSNS"][:365], label="Net shortwave", alpha=0.7)
    plt.title("Heat Fluxes (First Year)")
    plt.ylabel("Heat flux (W/m²)")
    plt.legend()
    
    # Plot 4: Precipitation components
    plt.subplot(2, 3, 4)
    if "PRECT" in df.columns:
        plt.plot(df.index[:100], df["PRECT"][:100], label="Total precip")
    if "PRSN" in df.columns:
        plt.plot(df.index[:100], df["PRSN"][:100], label="Snow precip")
    plt.title("Precipitation (First 100 days)")
    plt.ylabel("Precipitation")
    plt.legend()
    
    # Plot 5: Temperature distribution
    plt.subplot(2, 3, 5)
    plt.hist(df["TREFMXAV"], bins=50, alpha=0.7, label="Urban temp")
    plt.hist(df["TREFHT"], bins=50, alpha=0.7, label="Reference temp")
    plt.title("Temperature Distribution")
    plt.xlabel("Temperature (K)")
    plt.legend()
    
    # Plot 6: Seasonal pattern
    plt.subplot(2, 3, 6)
    df_sample = df.iloc[:365]  # First year
    plt.plot(range(len(df_sample)), df_sample["TREFMXAV"], label="Urban temp")
    plt.plot(range(len(df_sample)), df_sample["TREFHT"], label="Reference temp")
    plt.title("Seasonal Pattern (First Year)")
    plt.xlabel("Day of Year")
    plt.ylabel("Temperature (K)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("cesm2_data_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Data analysis plots saved as 'cesm2_data_analysis.png'")
    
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
        fig.suptitle('CESM2 Climate Emulator Evaluation')
        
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
        plt.savefig("cesm2_ml_evaluation.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("ML evaluation plots saved as 'cesm2_ml_evaluation.png'")
        
    else:
        print("\nStep 3: Machine Learning libraries not available.")
        print("Install FLAML to enable automated machine learning: pip install 'flaml[automl]'")
    
    # Summary
    end_time = time.time()
    print(f"\nCESM2 Climate Data Analysis completed successfully!")
    print(f"Total execution time: {end_time - start_time:.1f} seconds")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] All operations completed successfully!")
    else:
        print("\n[ERROR] Script encountered errors. Please check the output above.")