import numpy as np
import open3d as o3d

# Path to one KITTI Velodyne .bin file
file_path = r"D:\DC_code\datasets\2011_09_26\2011_09_26_drive_0001_sync\velodyne_points\data\0000000000.bin"

# Load point cloud (each point has x, y, z, reflectance)
points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)

# Keep only XYZ for visualization
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points[:, :3])

# Visualize
o3d.visualization.draw_geometries([pcd])