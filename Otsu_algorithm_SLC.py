#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, remove_small_holes
from rasterio import features
import geopandas as gpd
from shapely.geometry import Polygon, shape
import os
from osgeo import gdal 
#%%
def inversion_y_geometry(poly, height):
    """
    Takes a Polygon (or MultiPolygon) object, flips the Y coordinate 
    relative to the image height, and returns a new geometric object.
    """
    if poly is None or poly.is_empty:
        return None
        
    # Handle MultiPolygons (in case rasterio merges complex shapes)
    if poly.geom_type == 'MultiPolygon':
        from shapely.geometry import MultiPolygon
        return MultiPolygon([inversion_y_geometry(p, height) for p in poly.geoms])

    # 1. Correct the Exterior shell
    corrected_shell = [(x, height - y) for x, y in poly.exterior.coords]
    
    # 2. Correct any internal holes (Interiors)
    corrected_holes = []
    for interior in poly.interiors:
        hole_coords = [(x, height - y) for x, y in interior.coords]
        corrected_holes.append(hole_coords)

    return Polygon(shell=corrected_shell, holes=corrected_holes)

def otsu_for_sar_linear(array_stack, output_folder, otsu_multiplier=0.4):
    """
    Processes a temporal stack of SAR images in LINEAR scale to extract water bodies. 
    It uses a severe Otsu multiplier to isolate only the darkest pixels, 
    while protecting against coregistration NoData borders.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    n_images = array_stack.shape[0]
    
    for i in range(n_images):
        # ---------------------------------------------------------
        # 1. DATA PREPARATION (Linear Amplitude + Validity Mask)
        # ---------------------------------------------------------
        # Remove extra dimensions (e.g., from (1, H, W) to (H, W))
        img_amp = np.squeeze(array_stack[i].copy())
        
        # Identify valid pixels to ignore black coregistration borders
        valid_mask = (img_amp > 0) & (~np.isnan(img_amp))
        
        # Fill internal NaNs
        img_amp = np.nan_to_num(img_amp, nan=np.nanmedian(img_amp))
        
        # Apply Median Filter to reduce speckle
        print(f"Frame {i}: Applying median filter...")
        img_amp_filtered = median_filter(img_amp, size=7)

        # Normalize (0.0 to 1.0) based ONLY on valid linear pixels
        p_low, p_high = np.percentile(img_amp_filtered[valid_mask], [5, 95])
        img_norm = np.clip((img_amp_filtered - p_low) / (p_high - p_low), 0, 1)
        
        # ---------------------------------------------------------
        # 2. OTSU THRESHOLD CALCULATION (Linear Space)
        # ---------------------------------------------------------
        try:
            # Extract valid pixels, excluding extreme outliers (0.05 - 0.95)
            valid_pixels = img_norm[valid_mask & (img_norm > 0.05) & (img_norm < 0.95)]
            
            # Calculate pure Otsu on the linear distribution
            otsu_thresh = threshold_otsu(valid_pixels)
            
            # Apply severe custom multiplier (e.g., 0.4) to slice the bottom of the histogram
            custom_thresh = otsu_thresh * otsu_multiplier 
                
        except ValueError:
            print(f"Frame {i}: Unable to calculate Otsu threshold.")
            continue

        # ---------------------------------------------------------
        # 3. CLEAN MASK GENERATION
        # ---------------------------------------------------------
        # Pixel must be below the custom threshold AND be a valid pixel
        raw_mask = (img_norm < custom_thresh) & valid_mask
        
        # Morphological cleaning
        bool_mask = remove_small_objects(raw_mask, min_size=500)
        clean_mask = remove_small_holes(bool_mask, area_threshold=500).astype(np.uint8)

        # ---------------------------------------------------------
        # 4. VISUALIZATION (3-Panel Layout)
        # ---------------------------------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Panel 1: SAR Image (Convert to dB ONLY for human eye visualization)
        img_db_viz = 20 * np.log10(img_amp_filtered + 1e-12)
        vmin_db = 20 * np.log10(p_low + 1e-12)
        vmax_db = 20 * np.log10(p_high + 1e-12)
        
        im_s1 = axes[0].imshow(img_db_viz, cmap='gray', vmin=vmin_db, vmax=vmax_db)
        axes[0].set_title(f'Sentinel-1 Filtered (Frame {i})')
        axes[0].axis('off')
        fig.colorbar(im_s1, ax=axes[0], fraction=0.046, pad=0.04, label='Decibel (dB)')

        # Panel 2: Histogram Analysis
        axes[1].hist(valid_pixels, bins=100, color='gray', alpha=0.7, label='Valid Pixels')
        axes[1].axvline(otsu_thresh, color='red', linestyle='dotted', linewidth=1.5, label=f'Pure Otsu ({otsu_thresh:.2f})')
        axes[1].axvline(custom_thresh, color='blue', linestyle='dashed', linewidth=2, label=f'Custom Multiplier ({custom_thresh:.2f})')
        axes[1].set_title('Threshold Analysis (Linear Scale)')
        axes[1].set_xlabel('Linear Amplitude (0 - 1)')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Panel 3: Resulting Mask
        axes[2].imshow(clean_mask, cmap='Blues')
        axes[2].set_title('Cleaned Water Mask')
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()

        # ---------------------------------------------------------
        # 5. VECTORIZATION, AREA FILTERING, AND HOLE CLOSURE
        # ---------------------------------------------------------
        img_height = clean_mask.shape[0] 
        
        shapes_gen = list(features.shapes(clean_mask, mask=(clean_mask == 1)))
        inverted_polygons = []
        
        for geom, value in shapes_gen:
            poly_orig = shape(geom)
            poly_corr = inversion_y_geometry(poly_orig, img_height)
            if poly_corr is not None:
                inverted_polygons.append(poly_corr)
        
        if inverted_polygons:
            main_polygon = max(inverted_polygons, key=lambda p: p.area)
            solid_polygon = Polygon(main_polygon.exterior)
            
            gdf = gpd.GeoDataFrame({'geometry': [solid_polygon]}, crs=None)
            filename = os.path.join(output_folder, f"mask_frame_{i:02d}.shp")
            gdf.to_file(filename)
            
            print(f"Frame {i}: Saved main lake (Solid). Area: {solid_polygon.area:.2f} px².")
        else:
            print(f"Frame {i}: No water body detected.")

#%%
# --- EXECUTION BLOCK ---
# Path to your multi-temporal SAR stack
path_save = 'path_where_you_want_to_save_outputs'
path = r"path_to_your_sar_stack.tif"
open_arr = gdal.Open(path)
s1_stack_array = open_arr.ReadAsArray()

#%%
# Run the processing pipeline
otsu_for_sar_linear(s1_stack_array, output_folder=path_save, otsu_multiplier=0.4)