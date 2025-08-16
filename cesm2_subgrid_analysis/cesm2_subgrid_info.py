"""
CESM2 Subgrid Info Extractor

This script creates a subgrid info file for CESM2's CLM processing.

Why we need this script to save the a "CESM2_subgrid_info.nc" for CESM CLM processing?        
Because the CLM files uploaded to AWS only contain:      
- dimension: (member_id, time, landunit)          
- coordinates: member_id, and time   
    
In general, CESM's CLM variables are saved as (time, landunit).      
But usually we want to analyze the datasets with the format (time, lat, lon).     
So the workflow for CESM's CLM variables would be:
- (:, landunit) [1D] -> (:, landtype, lat, lon) [3D] -> (:, lat, lon) [2D]   

As a result, we at least need to know:   
- land1d_ixy (landunit): for mapping from 1D to 3D      
- land1d_jxy (landunit): for mapping from 1D to 3D          
- land1d_ityplunit (landunit): for mapping from 1D to 3D     
- lat: for setting up the list of lat     
- lon: for setting up the list of lon     

Reference: 
- https://github.com/zzheng93/CLM-1D-to-2D
- https://github.com/NCAR/ctsm_python_gallery/blob/master/notebooks/PFT-Gridding.ipynb
"""

import numpy as np
import pandas as pd
import xarray as xr
import os

class load_clm:
    """Class to load and process CESM2 CLM data"""
    
    def __init__(self, args):
        self.ds = xr.open_dataset(args)
        self.lat = self.ds.lat
        self.lon = self.ds.lon
        self.time = self.ds.time
        self.ixy = self.ds.land1d_ixy
        self.jxy = self.ds.land1d_jxy
        self.ltype = self.ds.land1d_ityplunit
        self.ltype_dict = {value:key for key, value in self.ds.attrs.items() if 'ltype_' in key.lower()} 
    
    def get2D(self, var_str):
        """Convert 1D landunit data to 2D gridded format"""
        var = self.ds[var_str]
        nlat = len(self.lat.values)
        nlon = len(self.lon.values)
        ntim = len(self.time.values)
        nltype = len(self.ltype_dict)
        
        # create an empty array
        gridded = np.full([ntim,nltype,nlat,nlon], np.nan)
        
        # assign the values
        gridded[:,
                self.ltype.values.astype(int) - 1, # Fortran arrays start at 1
                self.jxy.values.astype(int) - 1,
                self.ixy.values.astype(int) - 1] = var.values
                
        grid_dims = xr.DataArray(gridded, dims=("time","ltype","lat","lon"))
        grid_dims = grid_dims.assign_coords(time=self.time,
                                            ltype=[i for i in range(self.ltype.values.min(), 
                                                                    self.ltype.values.max()+1)],
                                            lat=self.lat.values,
                                            lon=self.lon.values)
        grid_dims.name = var_str
        return grid_dims

def create_demo_dataset():
    """Create a demo CESM2-like dataset for testing purposes"""
    print("Creating demo CESM2-like dataset...")
    
    # Create demo dimensions
    nlat, nlon = 192, 288  # CESM2 standard resolution
    nlandunit = 1000  # Reduced for demo
    ntime = 5  # Just a few time steps
    
    # Create coordinate arrays
    lat = np.linspace(-90, 90, nlat)
    lon = np.linspace(0, 358.75, nlon)
    time = pd.date_range('2095-01-01', periods=ntime, freq='D')
    
    # Create landunit mapping arrays (demo values)
    np.random.seed(42)  # For reproducible demo
    land1d_ixy = np.random.randint(1, nlon+1, nlandunit)
    land1d_jxy = np.random.randint(1, nlat+1, nlandunit)
    land1d_ityplunit = np.random.randint(1, 10, nlandunit)  # 9 land types
    
    # Create other required arrays
    land1d_lon = lon[land1d_ixy - 1]  # Convert to 0-based indexing
    land1d_lat = lat[land1d_jxy - 1]
    land1d_wtgcell = np.random.uniform(0, 1, nlandunit)
    land1d_active = np.ones(nlandunit, dtype=bool)
    
    # Create 2D grids
    landfrac = np.random.uniform(0, 1, (nlat, nlon))
    landmask = np.random.choice([0, 1], (nlat, nlon))
    
    # Create demo temperature data
    TREFMXAV = np.random.normal(280, 20, (ntime, nlandunit))  # Demo temperature data
    
    # Create xarray dataset
    ds = xr.Dataset({
        'TREFMXAV': (['time', 'landunit'], TREFMXAV),
        'land1d_ixy': (['landunit'], land1d_ixy),
        'land1d_jxy': (['landunit'], land1d_jxy),
        'land1d_ityplunit': (['landunit'], land1d_ityplunit),
        'land1d_lon': (['landunit'], land1d_lon),
        'land1d_lat': (['landunit'], land1d_lat),
        'land1d_wtgcell': (['landunit'], land1d_wtgcell),
        'land1d_active': (['landunit'], land1d_active),
        'landfrac': (['lat', 'lon'], landfrac),
        'landmask': (['lat', 'lon'], landmask),
    }, coords={
        'time': time,
        'lat': lat,
        'lon': lon,
        'landunit': np.arange(nlandunit)
    })
    
    # Add land type attributes (from original notebook)
    ds.attrs.update({
        'ltype_vegetated_or_bare_soil': 1,
        'ltype_crop': 2,
        'ltype_UNUSED': 3,
        'ltype_landice_multiple_elevation_classes': 4,
        'ltype_deep_lake': 5,
        'ltype_wetland': 6,
        'ltype_urban_tbd': 7,
        'ltype_urban_hd': 8,
        'ltype_urban_md': 9
    })
    
    # Save demo dataset
    demo_file = "./demo_cesm2_clm.nc"
    ds.to_netcdf(demo_file)
    print(f"Demo dataset saved as: {demo_file}")
    return demo_file

def main():
    """Main function to extract CESM2 subgrid information"""
    print("Starting CESM2 Subgrid Info Extraction...")
    
    # Define the file path - this would need to be adapted for your local setup
    # Original notebook used GLADE filesystem path
    fp = "/glade/campaign/cgd/cesm/CESM2-LE/timeseries/lnd/proc/tseries/day_1/TREFMXAV/"
    fn = "b.e21.BSSP370smbb.f09_g17.LE2-1281.019.clm2.h6.TREFMXAV.20950101-21001231.nc"
    full_path = fp + fn
    
    print(f"Attempting to load CLM data from: {full_path}")
    
    # Check if file exists (for GLADE users)
    if not os.path.exists(full_path):
        print("CESM2 CLM data file not found on GLADE filesystem.")
        print("Creating demo dataset for demonstration purposes...")
        full_path = create_demo_dataset()
        print("Using demo dataset instead of real CESM2 data.")
    
    try:
        # Load the CLM data
        print("Loading CLM data...")
        clm = load_clm(full_path)
        print("CLM data loaded successfully!")
        
        # Display land type dictionary
        print("\nLand type dictionary:")
        for key, value in clm.ltype_dict.items():
            print(f"  {key}: {value}")
        
        # Display dataset info
        print(f"\nDataset dimensions:")
        print(f"  Landunits: {len(clm.ds.landunit)}")
        print(f"  Time steps: {len(clm.time)}")
        print(f"  Latitude: {len(clm.lat)}")
        print(f"  Longitude: {len(clm.lon)}")
        
        # Extract and save subgrid info
        print("\nExtracting subgrid information...")
        subgrid_vars = ["lat", "lon", 
                       "land1d_ixy", "land1d_jxy", "land1d_ityplunit",
                       "land1d_lon", "land1d_lat",
                       "landfrac", "landmask", "land1d_wtgcell", "land1d_active"]
        
        subgrid_ds = clm.ds[subgrid_vars]
        output_file = "./CESM2_subgrid_info.nc"
        subgrid_ds.to_netcdf(output_file)
        print(f"Subgrid info saved to: {output_file}")
        
        # Display some sample data
        print("\nSample data from land1d_ixy (longitude indices):")
        print(f"  Shape: {clm.ds.land1d_ixy.shape}")
        print(f"  Sample values: {clm.ds.land1d_ixy.values[:10]} ...")
        
        print("\nSample data from land1d_jxy (latitude indices):")
        print(f"  Shape: {clm.ds.land1d_jxy.shape}")
        print(f"  Sample values: {clm.ds.land1d_jxy.values[:10]} ...")
        
        print("\nCESM2 Subgrid Info Extraction completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error processing CLM data: {e}")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] All operations completed successfully!")
    else:
        print("\n[ERROR] Script encountered errors. Please check the output above.")