"""
CESM1 Urban Areas Mask Creator

This script is used for creating a urban mask at the global scale for CESM1 data.

Reference:
- GitHub: https://github.com/ncar/cesm-lens-aws/
- (outdated) Reproduce CESM-LENS: http://gallery.pangeo.io/repos/NCAR/cesm-lens-aws/notebooks/kay-et-al-2015.v3.html
"""

import warnings
warnings.filterwarnings("ignore")
import intake_esm
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

def main():
    print("Starting CESM1 Urban Mask Creation...")
    
    # Step 0: load necessary packages and define parameters
    print("Step 0: Loading packages and defining parameters...")
    catalog_url = 'https://raw.githubusercontent.com/NCAR/cesm-lens-aws/main/intake-catalogs/aws-cesm1-le.json'
    experiment = "RCP85"
    frequency = "daily"
    urban_variable = "TREFMXAV_U"
    cam_variable = "TREFHT"
    
    # Step 1: load datasets
    print("Step 1: Loading datasets...")
    try:
        col = intake_esm.esm_datastore(catalog_url)
        col_subset = col.search(experiment=experiment, frequency=frequency, variable=urban_variable)
        dsets = col_subset.to_dataset_dict(zarr_kwargs={"consolidated": True}, 
                                           storage_options={"anon": True})["lnd.RCP85.daily"]
        print("Urban dataset loaded successfully!")
    except Exception as e:
        print(f"Error loading urban dataset: {e}")
        return
    
    # Step 2: find the urban gridcell
    print("Step 2: Finding urban gridcells...")
    # Given that urban gridcell is time-invariant, let's use member_id = 2 and time="2006-01-02"
    try:
        da = dsets.sel(member_id=2, time="2006-01-02")[urban_variable].load()
        print(f"Urban data shape: {da.shape}")
        
        # Plot the urban data
        plt.figure(figsize=(10, 6))
        da.plot()
        plt.title("CESM1 Urban Areas (TREFMXAV_U)")
        plt.savefig("urban_areas_plot.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("Urban areas plot saved as 'urban_areas_plot.png'")
    except Exception as e:
        print(f"Error processing urban data: {e}")
        return
    
    # Step 3: save the urban mask
    print("Step 3: Saving the urban mask...")
    try:
        mask = da.notnull().squeeze().drop(["time", "member_id"]).rename("mask")
        mask.to_netcdf("./CESM1_urban_mask.nc")
        print("Urban mask saved as 'CESM1_urban_mask.nc'")
    except Exception as e:
        print(f"Error saving urban mask: {e}")
        return
    
    # Step 4: load the urban mask
    print("Step 4: Loading and verifying the saved mask...")
    try:
        mask = xr.open_dataset("./CESM1_urban_mask.nc")["mask"]
        
        # Plot the mask
        plt.figure(figsize=(10, 6))
        mask.plot()
        plt.title("CESM1 Urban Mask")
        plt.savefig("urban_mask_plot.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("Urban mask plot saved as 'urban_mask_plot.png'")
    except Exception as e:
        print(f"Error loading/plotting mask: {e}")
        return
    
    # Step 5: apply the urban mask to CAM
    print("Step 5: Applying mask to CAM data...")
    try:
        # Load CAM data
        col_subset_cam = col.search(experiment=experiment, frequency=frequency, variable=cam_variable)
        dsets_cam = col_subset_cam.to_dataset_dict(zarr_kwargs={"consolidated": True}, 
                                                   storage_options={"anon": True})['atm.RCP85.daily']
        da_cam = dsets_cam.sel(member_id=2, time="2006-01-02")[cam_variable].load()
        print(f"CAM data shape: {da_cam.shape}")
        
        # Apply the mask to CAM data and calculate the difference
        da_cam_urban = da_cam.where(mask)
        
        # Create comparison plots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))
        da.plot(ax=ax1)
        ax1.set_title("Urban Temperature (TREFMXAV_U)")
        
        da_cam_urban.plot(ax=ax2)
        ax2.set_title("CAM Urban-masked Temperature")
        
        (da - da_cam_urban).rename("Urban Heat Island").plot(ax=ax3, cmap="bwr")
        ax3.set_title("Urban Heat Island Effect")
        
        plt.tight_layout()
        plt.savefig("urban_comparison_plots.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("Comparison plots saved as 'urban_comparison_plots.png'")
        
        # Check the dimensions
        city_count = da.to_dataframe().dropna().shape[0]
        print(f"City number: {city_count}")
        
        uhi_count = (da - da_cam_urban).rename("Urban Heat Island").to_dataframe().dropna().shape[0]
        print(f"Urban Heat Island data points: {uhi_count}")
        
        # Verify the expected count
        if uhi_count == 4439:
            print("[SUCCESS] Urban Heat Island data point count matches expected value (4439)")
        else:
            print(f"[WARNING] Urban Heat Island data point count ({uhi_count}) does not match expected value (4439)")
            
    except Exception as e:
        print(f"Error processing CAM data: {e}")
        return
    
    print("CESM1 Urban Mask Creation completed successfully!")

if __name__ == "__main__":
    main()