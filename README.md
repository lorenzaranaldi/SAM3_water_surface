Water Body Extraction (SAM3 & Otsu)
Repository for the extraction and validation of water masks from Sentinel-1 and Sentinel-2 satellite imagery, comparing Deep Learning (SAM3) with statistical thresholding (Otsu)

Main Files
SAM3_Otsu_GRD.py (GRD Data & Validation)
Automatically downloads data from Copernicus, applies SAM3 and Otsu, and calculates accuracy by comparing the results with manually digitized ground truth masks

Otsu_algorithm_SLC.py (Optimized Otsu on SLC images)
Advanced Otsu pipeline for raw SAR data (SLC). Applies spatial filters (despeckle), ignores coregistration black borders, and uses a severe multiplier on the linear amplitude to isolate the lake

