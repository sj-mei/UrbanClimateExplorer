"""
CESM2 to CMIP6 Climate Model Transfer Learning Demo

This script demonstrates training a machine learning model on CESM2 data and applying it to CMIP6 data.
CESM2 data serves as the training data, and the ML model trained on CESM2 data is applied to CMIP6 data.

Reference:     
- GitHub: https://github.com/NCAR/cesm2-le-aws    
- Data/Variables Information: 
    - https://ncar.github.io/cesm2-le-aws/model_documentation.html#data-catalog   
    - https://registry.opendata.aws/cmip6/   
- Reproduce CESM-LENS: https://github.com/NCAR/cesm2-le-aws/blob/main/notebooks/kay_et_al_lens2.ipynb    
- Finding CMIP6 data using intake-esm: https://nbviewer.org/github/awslabs/amazon-asdi/blob/main/examples/cmip6/notebooks/cmip6_airtemperature.ipynb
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
import math
import seaborn as sns

# Try to import required ML libraries
try:
    # Try both old and new FLAML import styles
    try:
        from flaml import AutoML
    except ImportError:
        from flaml.automl.automl import AutoML
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    FLAML_AVAILABLE = True
    print("FLAML and scikit-learn are available for machine learning.")
except ImportError as e:
    print(f"Warning: FLAML/sklearn not available ({e}). Machine learning functionality will be limited.")
    FLAML_AVAILABLE = False

# Try to import intake for CMIP6 data access
try:
    import intake
    import intake_esm
    INTAKE_AVAILABLE = True
except ImportError:
    print("Warning: intake-esm not available. CMIP6 data access will be limited.")
    INTAKE_AVAILABLE = False

# Try to import util module
try:
    import util
    UTIL_AVAILABLE = True
except ImportError:
    print("Warning: util module not found. Will create mock functions.")
    UTIL_AVAILABLE = False

def create_sample_config():
    """Create a sample configuration file for CESM2 to CMIP6 analysis"""
    config = {
        "model": "cesm2",
        "urban_type": "md",
        "city_loc": {"lat": 40.0150, "lon": -105.2705},
        "l_component": "lnd",
        "a_component": "atm",
        "experiment": "ssp370",
        "frequency": "daily",
        "cam_ls": ["TREFHT", "TREFHTMN", "TREFHTMX", "PSL", "PRECC", "PRECL", "PRECSC", "PRECSL"],
        "clm_ls": ["TREFMXAV"],
        "forcing_variant": "cmip6",
        "time_start": "2081-01-02", 
        "time_end": "2100-12-31",
        "member_id": 0,
        "estimator_list": ["extra_tree", "xgboost", "rf"],
        "time_budget": 60,
        "features": ["pr", "prsn", "psl", "tas", "tasmax", "tasmin"],
        "label": ["TREFMXAV"],
        "CMIP6_url": "https://cmip6-pds.s3.amazonaws.com/pangeo-cmip6.json",
        "activity_id": "ScenarioMIP",
        "experiment_id": "ssp370", 
        "institution_id": "NOAA-GFDL",
        "table_id": "day"
    }
    return config

def create_mock_cesm2_dataset(config):
    """Create a mock CESM2 dataset for demonstration"""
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
    seasonal_temp = 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    
    # Base temperature around 275K with seasonal variation
    base_temp = 275 + seasonal_temp + np.random.normal(0, 5, n_days)
    
    data = {
        'TREFHT': base_temp + np.random.normal(0, 2, n_days),
        'TREFHTMN': base_temp - 5 + np.random.normal(0, 2, n_days),
        'TREFHTMX': base_temp + 10 + np.random.normal(0, 3, n_days),
        'PSL': 101300 + 1000 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 500, n_days),
        'PRECC': np.abs(np.random.exponential(1e-5, n_days)),
        'PRECL': np.abs(np.random.exponential(1e-5, n_days)),
        'PRECSC': np.abs(np.random.exponential(1e-6, n_days)),
        'PRECSL': np.abs(np.random.exponential(1e-6, n_days)),
        'TREFMXAV': base_temp + 15 + np.random.normal(0, 4, n_days)  # Urban temperature higher
    }
    
    # Create xarray dataset
    ds = xr.Dataset({
        var: (['time'], data[var]) for var in data.keys()
    })
    
    # Add coordinates and time
    ds = ds.assign_coords({
        'time': time_range,
        'lat': config["city_loc"]["lat"],
        'lon': config["city_loc"]["lon"]
    })
    
    print(f"Mock CESM2 dataset created with {n_days} days of data")
    return ds

def create_mock_cmip6_dataset(config):
    """Create a mock CMIP6 dataset for demonstration"""
    print("Creating mock CMIP6 dataset for demonstration...")
    
    # Create time series
    start_date = pd.to_datetime(config["time_start"])
    end_date = pd.to_datetime(config["time_end"])
    time_range = pd.date_range(start_date, end_date, freq='D')
    n_days = len(time_range)
    
    # Set different random seed for CMIP6 to show model differences
    np.random.seed(123)
    
    # Create mock CMIP6 variables with slightly different patterns
    day_of_year = time_range.dayofyear
    seasonal_temp = 12 * np.sin(2 * np.pi * (day_of_year - 75) / 365)  # Slightly different seasonal pattern
    
    # Base temperature similar but slightly different from CESM2
    base_temp = 273 + seasonal_temp + np.random.normal(0, 4, n_days)
    
    # CMIP6 variable names
    data = {
        'pr': np.abs(np.random.exponential(2e-5, n_days)),  # Total precipitation
        'prsn': np.abs(np.random.exponential(5e-6, n_days)),  # Snow precipitation
        'psl': 101200 + 800 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 400, n_days),
        'tas': base_temp + np.random.normal(0, 2, n_days),
        'tasmin': base_temp - 4 + np.random.normal(0, 2, n_days),
        'tasmax': base_temp + 8 + np.random.normal(0, 3, n_days),
        'time': time_range,
        'lat': [config["city_loc"]["lat"]] * n_days,
        'lon': [config["city_loc"]["lon"]] * n_days,
        'member_id': ['r1i1p1f1'] * n_days,
        'height': [2.0] * n_days
    }
    
    df = pd.DataFrame(data)
    print(f"Mock CMIP6 dataset created with {n_days} days of data")
    return df

def lon_to_360(lon):
    """Convert longitude from -180,180 to 0,360 range"""
    return lon % 360

def mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, cam_ls, clm_ls, **kwargs):
    """Mock function to replace util.get_data when util module is not available"""
    config = create_sample_config()
    return create_mock_cesm2_dataset(config)

def main():
    """Main function to run CESM2 to CMIP6 transfer learning demo"""
    print("Starting CESM2 to CMIP6 Transfer Learning Demo...")
    start_time = time.time()
    
    # Step 0: Load configuration
    print("\nStep 0: Loading configuration...")
    config_file = "./config_cesm2_cmip6.json"
    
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
    
    print(f"Configuration loaded: {model} model, location: {city_loc}")
    
    # Step 1: Load CESM2 data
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
        print(f"Error loading real CESM2 data: {e}")
        print("Creating mock dataset instead...")
        ds = mock_get_data(model, city_loc, experiment, frequency, member_id, time_slice, 
                         cam_ls, clm_ls, forcing_variant=forcing_variant, urban_type=urban_type)
    
    # Convert to dataframe and create variable mapping
    print("Processing CESM2 data...")
    # Time is already a DatetimeIndex, no need to convert
    df = ds.to_dataframe().reset_index().dropna()
    
    # Variable mapping from CESM2 to CMIP6 naming convention
    mapping = {
        "PRSN": "prsn", 
        "PRECT": "pr",
        "PSL": "psl",
        "TREFHT": "tas",
        "TREFHTMN": "tasmin",
        "TREFHTMX": "tasmax"
    }
    
    # Add derived variables
    if "PRECSC" in df.columns and "PRECSL" in df.columns:
        df["PRSN"] = (df["PRECSC"] + df["PRECSL"]) * 1000  # Snow precipitation
    if "PRECC" in df.columns and "PRECL" in df.columns:
        df["PRECT"] = (df["PRECC"] + df["PRECL"]) * 1000   # Total precipitation
    
    df_cesm = df.rename(columns=mapping)
    
    print(f"CESM2 dataset shape: {df_cesm.shape}")
    
    # Split CESM2 data into training and testing
    print("Splitting CESM2 data for training and validation...")
    if FLAML_AVAILABLE:
        X_train, X_test, y_train, y_test = train_test_split(
            df_cesm[features], df_cesm[label], test_size=0.1, random_state=42)
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Testing set: {X_test.shape[0]} samples")
    
    # Step 2: Load CMIP6 data
    print("\nStep 2: Loading CMIP6 data...")
    
    try:
        if INTAKE_AVAILABLE:
            print("Attempting to load real CMIP6 data...")
            catalog = intake.open_esm_datastore(param["CMIP6_url"])
            catalog_subset = catalog.search(
                activity_id=param["activity_id"],
                experiment_id=param["experiment_id"], 
                institution_id=param["institution_id"],
                variable_id=features,
                table_id=param["table_id"]
            )
            datasets = catalog_subset.to_dataset_dict(zarr_kwargs={'consolidated': True, 'decode_times': True})
            
            if datasets:
                # Use the first available dataset
                dataset_key = list(datasets.keys())[0]
                print(f"Using CMIP6 dataset: {dataset_key}")
                
                df_cmip = datasets[dataset_key]\
                    .sel(member_id='r1i1p1f1',
                         time=slice(param["time_start"], param["time_end"]))\
                    .sel(lat=param["city_loc"]["lat"], 
                         lon=lon_to_360(param["city_loc"]["lon"]),
                         method="nearest")\
                    [features].load()\
                    .to_dataframe().reset_index()
                print("Real CMIP6 data loaded successfully!")
            else:
                raise Exception("No CMIP6 datasets found matching criteria")
        else:
            raise Exception("intake-esm not available")
            
    except Exception as e:
        print(f"Error loading real CMIP6 data: {e}")
        print("Creating mock CMIP6 dataset instead...")
        df_cmip = create_mock_cmip6_dataset(param)
    
    print(f"CMIP6 dataset shape: {df_cmip.shape}")
    
    # Step 3: Compare CESM2 and CMIP6 data distributions
    print("\nStep 3: Comparing CESM2 training and CMIP6 data distributions...")
    
    fig = plt.figure(figsize=(18, 6))
    for idx, var in enumerate(features, 1):
        ax = fig.add_subplot(2, 3, idx)
        if var in df_cesm.columns and var in df_cmip.columns:
            df_cesm[var].plot.kde(ax=ax, label="CESM2", alpha=0.7)
            df_cmip[var].plot.kde(ax=ax, label="CMIP6", alpha=0.7)
            ax.set_title(f'{var} Distribution')
            ax.legend()
        else:
            ax.text(0.5, 0.5, f'{var}\nNot Available', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{var} - Data Missing')
    
    plt.tight_layout()
    plt.savefig("cesm2_cmip6_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Data comparison plots saved as 'cesm2_cmip6_comparison.png'")
    
    # Step 4: Machine Learning
    if FLAML_AVAILABLE:
        print("\nStep 4: Training machine learning model on CESM2 data...")
        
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
        
        # Train the model on CESM2 data
        automl.fit(X_train=X_train, y_train=y_train.values, **automl_settings, verbose=-1)
        
        ml_end_time = time.time()
        print(f"Model training completed in {ml_end_time - ml_start_time:.1f} seconds")
        print(f"Best estimator: {automl.model.estimator}")
        
        # Evaluate model on CESM2 test data
        print("\nEvaluating model on CESM2 test data:")
        y_pred = automl.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_true=y_test, y_pred=y_pred))
        test_r2 = r2_score(y_true=y_test, y_pred=y_pred)
        print(f"RMSE: {test_rmse:.3f}")
        print(f"R2: {test_r2:.3f}")
        
        # Apply model to CMIP6 data
        print("\nApplying trained model to CMIP6 data...")
        df_cmip[label[0]] = automl.predict(df_cmip[features]).reshape(-1)
        
        print("Model transfer completed successfully!")
        
        # Step 5: Visualization of results
        print("\nStep 5: Creating result visualizations...")
        
        # Time series comparison
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle('CESM2 to CMIP6 Transfer Learning Results')
        
        # Plot 1: Maximum temperature comparison
        df_cesm["tasmax"][:365].plot(label="CESM2", c="blue", ax=ax1, alpha=0.8)
        df_cmip["tasmax"][:365].plot(label="CMIP6", c="red", ax=ax1, alpha=0.8)
        ax1.set_title("Near-surface Air Temperature (tasmax) - First Year")
        ax1.set_ylabel("Temperature (K)")
        ax1.legend()
        
        # Plot 2: Urban temperature comparison
        df_cesm[label[0]][:365].plot(label="CESM2", c="blue", ax=ax2, alpha=0.8)
        df_cmip[label[0]][:365].plot(label="CMIP6 (predicted)", c="red", ax=ax2, alpha=0.8)
        ax2.set_title("Urban Daily Maximum Temperature (TREFMXAV)")
        ax2.set_ylabel("Temperature (K)")
        ax2.legend()
        
        # Plot 3: Urban heat island effect
        uhi_cesm = (df_cesm[label[0]] - df_cesm["tasmax"])[:365]
        uhi_cmip = (df_cmip[label[0]] - df_cmip["tasmax"])[:365]
        uhi_cesm.plot(label="CESM2", c="blue", ax=ax3, alpha=0.8)
        uhi_cmip.plot(label="CMIP6 (predicted)", c="red", ax=ax3, alpha=0.8)
        ax3.set_title("Urban Heat Island Effect (TREFMXAV - tasmax)")
        ax3.set_ylabel("Temperature Difference (K)")
        ax3.set_xlabel("Day of Year")
        ax3.legend()
        
        plt.tight_layout()
        plt.savefig("cesm2_cmip6_transfer_results.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("Transfer learning results saved as 'cesm2_cmip6_transfer_results.png'")
        
        # Create density plots for model comparison
        print("Creating density comparison plots...")
        
        # Temperature difference scatter plot
        try:
            x = df_cesm["tasmax"] - df_cmip["tasmax"]
            y = df_cesm[label[0]] - df_cmip[label[0]]
            
            plot = sns.jointplot(x=x, y=y, kind="kde", cmap='hot_r', n_levels=60, fill=True)
            plot.ax_joint.set_xlim(-2.5, 15)
            plot.ax_joint.set_ylim(-2.5, 15)
            plot.ax_joint.plot([-2.5, 15], [-2.5, 15], 'b-', linewidth=2)
            plot.set_axis_labels("Temperature Difference (CESM2 - CMIP6)", "Urban Temp Difference (CESM2 - CMIP6)")
            plt.savefig("temperature_difference_density.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            # Urban heat island comparison
            x = df_cesm[label[0]] - df_cesm["tasmax"]
            y = df_cmip[label[0]] - df_cmip["tasmax"]
            
            plot = sns.jointplot(x=x, y=y, kind="kde", cmap='hot_r', n_levels=60, fill=True)
            plot.ax_joint.set_xlim(-0.5, 2.5)
            plot.ax_joint.set_ylim(-0.5, 2.5)
            plot.ax_joint.set_xlabel("CESM2 UHI Effect (K)")
            plot.ax_joint.set_ylabel("CMIP6 UHI Effect (K)")
            plot.ax_joint.plot([-0.5, 2.5], [-0.5, 2.5], 'b-', linewidth=2)
            plt.savefig("uhi_effect_comparison.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            print("Density plots saved as 'temperature_difference_density.png' and 'uhi_effect_comparison.png'")
        except Exception as e:
            print(f"Error creating density plots: {e}")
        
    else:
        print("\nStep 4: Machine Learning libraries not available.")
        print("Install FLAML and scikit-learn to enable transfer learning: pip install flaml scikit-learn")
    
    # Summary
    end_time = time.time()
    print(f"\nCESM2 to CMIP6 Transfer Learning Demo completed successfully!")
    print(f"Total execution time: {end_time - start_time:.1f} seconds")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] All operations completed successfully!")
    else:
        print("\n[ERROR] Script encountered errors. Please check the output above.")