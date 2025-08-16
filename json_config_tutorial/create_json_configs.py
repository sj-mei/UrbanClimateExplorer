"""
JSON Configuration File Creator for Urban Climate Explorer

This script demonstrates how to create JSON configuration files for CESM1 and CESM2 climate data analysis.

JSON is an open standard file format and data interchange format that uses human-readable text 
to store and transmit data objects.

References:
- JSON format: https://en.wikipedia.org/wiki/JSON
- CESM1 variables: https://ncar.github.io/cesm-lens-aws/#data-catalog
- CESM2 variables: https://ncar.github.io/cesm2-le-aws/model_documentation.html#data-catalog
"""

import json
import os

def create_cesm1_config():
    """Create a sample CESM1 configuration"""
    cesm1_config = {
        "model": "cesm1",
        "urban_type": "md",
        "city_loc": {"lat": 40.1164, "lon": -88.2434}, 
        "l_component": "lnd",
        "a_component": "atm",
        "experiment": "RCP85",
        "frequency": "daily",
        "cam_ls": ["TREFHT", "TREFHTMX", "FLNS", "FSNS", "PRECSC", "PRECSL", "PRECT", "QBOT", "UBOT", "VBOT"], 
        "clm_ls": ["TREFMXAV_U"], 
        "forcing_variant": "cmip6",
        "time_start": "2081-01-02", 
        "time_end": "2100-12-31", 
        "member_id": [2], 
        "estimator_list": ["lgbm", "xgboost", "rf", "extra_tree"], 
        "time_budget": 15, 
        "features": ["FLNS", "FSNS", "PRECT", "PRSN", "QBOT", "TREFHT", "UBOT", "VBOT"], 
        "label": ["TREFMXAV_U"]
    }
    return cesm1_config

def create_cesm2_config():
    """Create a sample CESM2 configuration"""
    cesm2_config = {
        "model": "cesm2",
        "urban_type": "md",
        "city_loc": {"lat": 40.1164, "lon": -88.2434}, 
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
        "time_budget": 15, 
        "features": ["FLNS", "FSNS", "PRECT", "PRSN", "TREFHT"], 
        "label": ["TREFMXAV"]
    }
    return cesm2_config

def create_cesm2_cmip6_config():
    """Create a sample CESM2 to CMIP6 configuration"""
    cesm2_cmip6_config = {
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
        "member_id": [0],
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
    return cesm2_cmip6_config

def print_parameter_explanations():
    """Print explanations for all configuration parameters"""
    print("\n" + "="*80)
    print("CONFIGURATION PARAMETER EXPLANATIONS")
    print("="*80)
    
    explanations = {
        "model": "string - 'cesm1' or 'cesm2'",
        "urban_type": "string - e.g., 'tbd' (Tall Building District), 'hd' (High Density), 'md' (Medium Density)",
        "city_loc": "dict - city's lat and lon, e.g., {'lat': 40.1164, 'lon': -88.2434}",
        "l_component": "string - component name of CLM, default 'lnd'",
        "a_component": "string - component name of CAM, default 'atm'",
        "experiment": "string - e.g., 'RCP85' (RCP 8.5 runs) for CESM1, 'ssp370' for CESM2",
        "frequency": "string - e.g., 'daily' or 'monthly'",
        "cam_ls": "list of strings - CAM (atmospheric forcing) variables",
        "clm_ls": "list of strings - CLM (land) variables",
        "forcing_variant": "string - biomass forcing variant, e.g., 'cmip6', 'smbb'",
        "time_start": "string - start date, e.g., '2081-01-02'",
        "time_end": "string - end date, e.g., '2100-12-31'",
        "member_id": "list - ensemble member ID(s)",
        "estimator_list": "list of strings - ML estimators, e.g., ['lgbm', 'xgboost', 'rf', 'extra_tree']",
        "time_budget": "int - total ML training time in seconds",
        "features": "list of strings - features (predictors) for ML",
        "label": "list of strings - target variable to predict"
    }
    
    for param, description in explanations.items():
        print(f"{param:20}: {description}")
    
    print("\n" + "="*80)
    print("KEY DIFFERENCES BETWEEN CESM1 AND CESM2:")
    print("="*80)
    print("- CESM1 uses member_id as integers (e.g., [2])")
    print("- CESM2 uses member_id as strings (e.g., ['r1i1231p1f1'])")
    print("- CESM1 experiment: 'RCP85'")
    print("- CESM2 experiment: 'ssp370'")
    print("- CESM1 urban variable: 'TREFMXAV_U'")
    print("- CESM2 urban variable: 'TREFMXAV'")
    print("- CESM2 excludes QBOT, UBOT, VBOT due to level merging issues")
    print("="*80)

def main():
    """Main function to create and save JSON configuration files"""
    print("JSON Configuration File Creator for Urban Climate Explorer")
    print("="*60)
    
    # Print parameter explanations
    print_parameter_explanations()
    
    print("\nCreating JSON configuration files...")
    
    # Create configurations
    cesm1_config = create_cesm1_config()
    cesm2_config = create_cesm2_config()
    cesm2_cmip6_config = create_cesm2_cmip6_config()
    
    # Define output files
    config_files = {
        "config_cesm1.json": cesm1_config,
        "config_cesm2.json": cesm2_config,
        "config_cesm2_cmip6.json": cesm2_cmip6_config
    }
    
    # Save configuration files
    for filename, config in config_files.items():
        with open(filename, "w") as outfile:
            json.dump(config, outfile, indent=4)
        print(f"[OK] Created: {filename}")
    
    print(f"\n{len(config_files)} JSON configuration files created successfully!")
    
    # Demonstrate loading a configuration file
    print("\nDemonstrating how to load a JSON configuration:")
    print("-" * 50)
    
    # Load CESM1 config as example
    with open("config_cesm1.json", 'r') as load_f:
        loaded_config = json.load(load_f)
    
    print("Loaded CESM1 configuration:")
    print(json.dumps(loaded_config, indent=2))
    
    # Show how to access specific parameters
    print(f"\nExample parameter access:")
    print(f"Model: {loaded_config['model']}")
    print(f"City location: {loaded_config['city_loc']}")
    print(f"Features: {loaded_config['features']}")
    print(f"Label: {loaded_config['label']}")
    
    # Create custom configuration example
    print("\nCreating a custom configuration example...")
    custom_config = {
        "model": "cesm1",
        "urban_type": "hd",  # High density urban area
        "city_loc": {"lat": 34.0522, "lon": -118.2437},  # Los Angeles
        "experiment": "RCP85",
        "frequency": "daily",
        "time_start": "2090-01-01",
        "time_end": "2099-12-31",
        "member_id": [5, 10, 15],  # Multiple ensemble members
        "time_budget": 120,  # 2 minutes
        "features": ["TREFHT", "FLNS", "FSNS", "PRECT"],
        "label": ["TREFMXAV_U"]
    }
    
    with open("config_custom_example.json", "w") as outfile:
        json.dump(custom_config, outfile, indent=4)
    print("[OK] Created: config_custom_example.json (Los Angeles, High Density)")
    
    print("\nConfiguration files are ready for use with Urban Climate Explorer!")
    print("You can modify these files to suit your specific research needs.")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] JSON configuration creation completed!")
    else:
        print("\n[ERROR] Script encountered errors. Please check the output above.")