import open3d as o3d

# Demo dataset load karte hain jo Open3D ke andar already aata hai
pcd = o3d.data.DemoICPPointClouds()  # Ye 2 point clouds download karega (source & target)

# Ek point cloud ko read karte hain
source = o3d.io.read_point_cloud(pcd.paths[0])
target = o3d.io.read_point_cloud(pcd.paths[1])

# Visualize karte hain
print(source)  # point cloud ke details print karega (kitne points, etc.)
o3d.visualization.draw_geometries([source], window_name="Source Point Cloud")

print(target)
o3d.visualization.draw_geometries([target], window_name="Target Point Cloud")
