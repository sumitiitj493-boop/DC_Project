 

import numpy as np
import open3d as o3d


def read_calib(calib_path):
    """
    Reads KITTI calib.txt file.
    Returns dict of projection/extrinsic matrices.
    """
    data = {}
    with open(calib_path, 'r') as f:
        for line in f:
            key, vals = line.split(':', 1)
            vals = np.fromstring(vals, sep=' ')
            if key.strip() == 'Tr':  # Velodyne -> Camera
                Tr = vals.reshape(3, 4)
                Tr_h = np.vstack([Tr, [0, 0, 0, 1]])  # make 4x4
                data['T_velo2cam'] = Tr_h
            else:
                data[key.strip()] = vals.reshape(3, 4)
    return data


def read_poses(poses_path):
    """
    Reads KITTI poses.txt (odometry ground truth).
    Returns list of 4x4 numpy arrays: T_cam->world for each frame.
    """
    poses = []
    with open(poses_path, 'r') as f:
        for line in f:
            vals = np.fromstring(line, sep=' ')
            T = np.eye(4)
            T[:3, :4] = vals.reshape(3, 4)
            poses.append(T)
    return poses


def get_T_l_to_g_list(calib_path, poses_path):
    """
    Computes T(l->g) = T(cam->world) * T(velo->cam) for each frame.
    Returns: list of 4x4 matrices.
    """
    calib = read_calib(calib_path)
    T_velo2cam = calib['T_velo2cam']
    poses = read_poses(poses_path)

    T_l_to_g = [T_cam2world @ T_velo2cam for T_cam2world in poses]
    return T_l_to_g


def get_T_4x4_list(T_l_to_g_list):
    """
    T_l_to_g is the array of positions of velodyne in global frame
    T_4x4 is matrix to tranform Po to P1
    """

    T_4x4_list = []
    for i in range(len(T_l_to_g_list)-1):
        T_4x4 = T_l_to_g_list[i+1] @ np.linalg.inv(T_l_to_g_list[i])
        T_4x4_list.append(T_4x4)
    return T_4x4_list


def transform_to_future(local_velo_points, T_4x4_list, T_l_to_g_list):
    """
    Convert initial local velodyne points to future local velodyne points.
    Formula used is P1 = T_to_g^-1 * T_4x4 * T_to_g * P0
    For list of points, P[i+1] =  T_to_g[i]^-1 * T_4x4[i] * T_to_g[i] * P[i]
    """
    # Extract XYZ coordinates
    points_xyz = local_velo_points[:, :3]
    
    # Store intensity values if they exist
    has_intensity = local_velo_points.shape[1] >= 4
    intensity = local_velo_points[:, 3:] if has_intensity else None
    
    # Convert to homogeneous coordinates
    homogeneous_points = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1))])
    
    # Initialize future points as the current homogeneous points
    future_points = homogeneous_points.copy()

    for i in range(len(T_4x4_list)):
        T_to_g_inv = np.linalg.inv(T_l_to_g_list[i])
        T_4x4 = T_4x4_list[i]
        T_to_g = T_l_to_g_list[i]

        # Transform points
        future_points = (T_to_g_inv @ T_4x4 @ T_to_g @ future_points.T).T

    # Convert back from homogeneous coordinates to 3D
    future_points_xyz = future_points[:, :3]
    
    # Reattach intensity values if they exist
    if has_intensity:
        return np.hstack([future_points_xyz, intensity])
    else:
        return future_points_xyz

def tranform_point_to_future(point, T_4x4, T_l_to_g):
    """
    Convert a single point from local velodyne frame to future local velodyne frame.
    Formula used is P1 = T_to_g^-1 * T_4x4 * T_to_g * P0
    """
    # Convert to homogeneous coordinates
    point_h = np.hstack([point[:3], 1])  # Ignore intensity if present

    T_to_g_inv = np.linalg.inv(T_l_to_g)

    # Transform point
    future_point_h = T_to_g_inv @ T_4x4 @ T_l_to_g @ point_h

    # Convert back from homogeneous coordinates to 3D
    future_point = future_point_h[:3]

    # Reattach intensity if it exists
    if point.shape[0] == 4:
        return np.hstack([future_point, point[3]])
    else:
        return future_point

    
def read_velodyne_bin(bin_path: str) -> np.ndarray:
    """
    Read a Velodyne .bin file from KITTI dataset and return (N x 4).
    Each row = [x, y, z, reflectance]
    """
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return points


def visualize(points: np.ndarray, voxel_size: float = None):
    """
    Visualize a point cloud using Open3D.
    
    Args:
        points (np.ndarray): (N x 3) or (N x 4) matrix. If Nx4, only XYZ are used.
        voxel_size (float, optional): If given, downsample the cloud for faster rendering.
    """
    # Ensure input is Nx3
    if points.shape[1] == 4:
        points_xyz = points[:, :3]
    elif points.shape[1] == 3:
        points_xyz = points
    else:
        raise ValueError("Points must be Nx3 or Nx4.")

    # Convert to Open3D format
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_xyz)

    # Optional: assign colors based on intensity if Nx4
    if points.shape[1] == 4:
        intensities = points[:, 3]
        # Normalize to [0,1] for Open3D coloring
        intensities = (intensities - intensities.min()) / (intensities.ptp() + 1e-8)
        colors = np.repeat(intensities[:, None], 3, axis=1)  # grayscale
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # Downsample if requested
    if voxel_size is not None:
        pcd = pcd.voxel_down_sample(voxel_size)

    # Launch Open3D visualizer
    o3d.visualization.draw_geometries([pcd])

def visualize_both(local_points, global_points):
    # Strip to xyz if needed
    local_xyz = local_points[:, :3] if local_points.shape[1] == 4 else local_points
    global_xyz = global_points[:, :3] if global_points.shape[1] == 4 else global_points

    # Create Open3D point clouds
    pcd_local = o3d.geometry.PointCloud()
    pcd_local.points = o3d.utility.Vector3dVector(local_xyz)
    pcd_local.paint_uniform_color([1, 0, 0])  # red for local

    pcd_global = o3d.geometry.PointCloud()
    pcd_global.points = o3d.utility.Vector3dVector(global_xyz)
    pcd_global.paint_uniform_color([0, 1, 0])  # green for global

    o3d.visualization.draw_geometries([pcd_local, pcd_global])




if __name__ == "__main__":

    # File paths
    bin_file = r"datasets\00\velodyne\000000.bin"
    calib_path = r"datasets\00\calib.txt"
    poses_path = r"datasets\00\poses.txt"

    # Read points
    local_velo_points = read_velodyne_bin(bin_file)

    # Get transformations for all frames
    T_l_to_g_list = get_T_l_to_g_list(calib_path, poses_path)

    # Get T_4x4 list
    T_4x4_list = get_T_4x4_list(T_l_to_g_list)

    # Transform a single point to future frame (for testing)
    frame_idx = 1
    test_point = local_velo_points[frame_idx]
    future_test_point = tranform_point_to_future(test_point, T_4x4_list[frame_idx], T_l_to_g_list[frame_idx])
    print("Original point:", test_point)
    print("Predicted future point:", future_test_point)
    print("Actual future point:", read_velodyne_bin(r"datasets\00\velodyne\000001.bin")[frame_idx])


    # #Transform to future frame
    # local_velo_future_points = transform_to_future(local_velo_points, T_4x4_list, T_l_to_g_list)

    # #Visualize predicted and actual future points
    # visualize(local_velo_points) # Current frame
    # visualize(local_velo_future_points) # Predicted future frame
    # visualize_both(local_velo_future_points, read_velodyne_bin(r"datasets\00\velodyne\000001.bin")) # Compare predicted vs actual future frame
