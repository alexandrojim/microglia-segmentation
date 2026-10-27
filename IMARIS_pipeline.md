IMARIS version: 11.1.0

Pipeline: 

1. Image processing (channel 2, the one containing the filaments): Gaussian filter (sigma: 0.5), background subtraction (sigma: 50), gamma correction (0 0.95 0 0)

2. Surface parameters:

[Source]

Enable Rebuild = false

[Algorithm]

Enable Region Of Interest = false

Enable Region Growing = true

Enable Tracking = false

Enable Classify = false

Enable Shortest Distance = true

Enable SurfacesROI = false

[Segmentation Setup]

Source Channel Index = 4

Enable Smooth = true

Surface Grain Size = 0.800 µm

Enable Eliminate Background = true

Diameter Of Largest Sphere = 15.0 µm

[Threshold]

Active Threshold = true

Enable Automatic Threshold = false

Manual Threshold Value = 228.892

Active Threshold B = false

Region Growing Estimated Diameter = 10.0 µm

Region Growing Morphological Split = false

[Filter Seed Points]

"Quality" above 98.4

[Filter Surfaces]

"Number of Voxels Img=1" above 10.0



3. Image processing: (channel 2, the one containing the filaments): Gaussian filter (sigma: 0.5), background subtraction (sigma: 10), median filter (size: 3 3 1), gamma correction (0 1.2 0 0)



4. Filament creation parameters:

[Source]

Rebuild = false

[Algorithm]

Name = Autopath (no loops)

Segment Start Point = true

Detect Spines = false

Enable Regions of Interest = false

Track (over time) = false

[Soma Starting Points]

Segment Channel Index = 5

Segment Starting Point Diameter = 10.1 µm

Calculate Soma Model = true

[Filter Starting Points]

Segment Starting Point Threshold Low = 356.745

Segment Starting Point Threshold High = Automatic

[Check Soma Segmentation]

Render Soma Model = true

[Seed Points for Segments]

Segment Seed Point Diameter = 1.00 µm

Segment Seed Point Diameter Max = 1.10 µm

[Filter Seed Points for Segments]

Segment Seed Point Threshold = 405.423

Diameter around Starting Point(s) to remove Seed Points = 10.1 µm

Segment Diameter Filter Strengthness = 4

[Terminal Segment Postfilter]
