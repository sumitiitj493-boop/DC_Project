
import numpy as np
import open3d as o3d
from pathlib import Path
import sys
import argparse

# ================== Utility Functions ==================
def read_calib(calib_path):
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
    poses = []
    with open(poses_path, 'r') as f:
        for line in f:
            vals = np.fromstring(line, sep=' ')
            T = np.eye(4)
            T[:3, :4] = vals.reshape(3, 4)
            poses.append(T)
    return poses

def get_T_l_to_g_list(calib_path, poses_path):
    calib = read_calib(calib_path)
    T_velo2cam = calib['T_velo2cam']
    poses = read_poses(poses_path)
    T_l_to_g = [T_cam2world @ T_velo2cam for T_cam2world in poses]
    return T_l_to_g

def get_T_4x4_list(T_l_to_g_list):
    T_4x4_list = []
    for i in range(len(T_l_to_g_list)-1):
        T_4x4 = T_l_to_g_list[i+1] @ np.linalg.inv(T_l_to_g_list[i])
        T_4x4_list.append(T_4x4)
    return T_4x4_list

def read_velodyne_bin(bin_path: str) -> np.ndarray:
    return np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)

def visualize_two(pcd1, pcd2):
    o3d.visualization.draw_geometries([pcd1, pcd2])

# ================== Animation ==================
def animate_original_frames(base_dir, start_idx, num_future, voxel_size=None):
    """Show original point clouds without any transformations"""
    base = Path(base_dir)
    all_bins = sorted((p for p in base.glob("*.bin")), key=lambda p: int(p.stem))

    frames = [p for p in all_bins if int(p.stem) >= start_idx]
    if num_future is not None:
        frames = frames[:num_future]

    if not frames:
        raise FileNotFoundError(f"No .bin files found in {base} at or after index {start_idx}.")

    def load_xyz(bin_path: Path) -> np.ndarray:
        pts = read_velodyne_bin(str(bin_path))[:, :3]
        if voxel_size:
            tmp = o3d.geometry.PointCloud()
            tmp.points = o3d.utility.Vector3dVector(pts)
            tmp = tmp.voxel_down_sample(voxel_size)
            pts = np.asarray(tmp.points)
        return pts

    first_xyz = load_xyz(frames[0])
    if first_xyz.size == 0:
        raise ValueError(f"Point cloud is empty for frame {frames[0].name}")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Original Point Clouds")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(first_xyz)
    pcd.paint_uniform_color([0, 1, 0])  # Green

    vis.add_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()

    print("Showing original point clouds...")
    for i, p in enumerate(frames[1:]):
        actual_points = load_xyz(p)
        pcd.points = o3d.utility.Vector3dVector(actual_points)

        vis.update_geometry(pcd)
        vis.poll_events()
        vis.update_renderer()

        import time
        time.sleep(0.1)

    vis.destroy_window()

def animate_predicted_frames(base_dir, start_idx, num_future, T_l_to_g_list, T_4x4_list, voxel_size=None):
    """Show predicted (red) vs actual (green) point clouds.
    
    Prediction is done in LiDAR frame using chained relative transforms.
    For visualization, both actual and predicted are placed into the world frame.
    """

    base = Path(base_dir)
    all_bins = sorted((p for p in base.glob("*.bin")), key=lambda p: int(p.stem))
    frames = [p for p in all_bins if int(p.stem) >= start_idx]
    if num_future is not None:
        frames = frames[:num_future]
    if not frames:
        raise FileNotFoundError(f"No .bin files found in {base} at or after index {start_idx}.")

    def load_xyz(bin_path: Path) -> np.ndarray:
        pts = read_velodyne_bin(str(bin_path))[:, :3]
        if voxel_size:
            tmp = o3d.geometry.PointCloud()
            tmp.points = o3d.utility.Vector3dVector(pts)
            tmp = tmp.voxel_down_sample(voxel_size)
            pts = np.asarray(tmp.points)
        return pts

    # --- Seed with first frame ---
    first_xyz = load_xyz(frames[0])
    if first_xyz.size == 0:
        raise ValueError(f"Point cloud is empty for frame {frames[0].name}")

    pts0_h = np.hstack([first_xyz, np.ones((first_xyz.shape[0], 1))])
    actual_points = (T_l_to_g_list[0] @ pts0_h.T).T[:, :3]
    predicted_points = actual_points.copy()  # seed prediction in world

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Predicted vs Actual Point Clouds")

    pcd_pred = o3d.geometry.PointCloud()
    pcd_actual = o3d.geometry.PointCloud()

    pcd_actual.points = o3d.utility.Vector3dVector(actual_points)
    pcd_actual.paint_uniform_color([0, 1, 0])   # green
    pcd_pred.points = o3d.utility.Vector3dVector(predicted_points)
    pcd_pred.paint_uniform_color([1, 0, 0])     # red

    vis.add_geometry(pcd_pred)
    vis.add_geometry(pcd_actual)
    vis.poll_events()
    vis.update_renderer()

    print("Showing predicted (red) vs actual (green) point clouds...")

    # --- Predict and compare over time ---
    for step, path_cur in enumerate(frames[1:], start=1):
        # Actual cloud in world frame
        pts = load_xyz(path_cur)
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1))])
        actual_points = (T_l_to_g_list[step] @ pts_h.T).T[:, :3]
        pcd_actual.points = o3d.utility.Vector3dVector(actual_points)

        # Predict next frame
        if step - 1 < len(T_4x4_list):
            T_rel = T_4x4_list[step - 1]
            pred_h = np.hstack([predicted_points, np.ones((predicted_points.shape[0], 1))])
            predicted_points = (T_rel @ pred_h.T).T[:, :3]
        # else: keep last prediction

        pcd_pred.points = o3d.utility.Vector3dVector(predicted_points)

        # Drift metrics
        if predicted_points.size and actual_points.size:
            centroid_pred = predicted_points.mean(axis=0)
            centroid_act = actual_points.mean(axis=0)
            centroid_drift = np.linalg.norm(centroid_pred - centroid_act)

            n = min(predicted_points.shape[0], actual_points.shape[0])
            if n > 0:
                diff = ((predicted_points[:n] - predicted_points[:n].mean(axis=0)) -
                        (actual_points[:n] - actual_points[:n].mean(axis=0)))
                rms = np.sqrt((diff ** 2).sum(axis=1).mean())
            else:
                rms = float('nan')

            print(f"Frame {step:03d}: centroid drift={centroid_drift:.3f} m | approx RMS={rms:.3f} m")

        vis.update_geometry(pcd_pred)
        vis.update_geometry(pcd_actual)
        vis.poll_events()
        vis.update_renderer()

        import time
        time.sleep(0.1)

    vis.destroy_window()

# ================== Main ==================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KITTI LiDAR odometry visualization")
    parser.add_argument("--start", type=int, default=0, help="Start frame index")
    parser.add_argument("--frames", type=int, default=320, help="Number of frames to show (per animation)")
    parser.add_argument("--voxel", type=float, default=None, help="Optional voxel size for downsampling")
    parser.add_argument("--no-original", action="store_true", help="Skip original-only animation")
    parser.add_argument("--no-predicted", action="store_true", help="Skip predicted vs actual animation")
    parser.add_argument("--pause", action="store_true", help="Pause between animations if in interactive terminal")
    args = parser.parse_args()

    # Resolve paths relative to this script's directory (expects dataset folder "00")
    script_dir = Path(__file__).resolve().parent
    dataset_root = script_dir / "00"
    base_dir = dataset_root / "velodyne"
    calib_path = dataset_root / "calib.txt"
    poses_path = dataset_root / "poses.txt"

    # Check required files
    missing = []
    if not calib_path.exists():
        missing.append(str(calib_path))
    if not poses_path.exists():
        missing.append(str(poses_path))
    if not base_dir.exists():
        missing.append(str(base_dir))
    if missing:
        raise FileNotFoundError(
            "Required KITTI files not found. Checked:\n" + "\n".join(missing)
            + "\nEnsure the dataset folder '00' is inside the same folder as this script."
        )

    T_l_to_g_list = get_T_l_to_g_list(str(calib_path), str(poses_path))
    T_4x4_list = get_T_4x4_list(T_l_to_g_list)

    def safe_pause(msg: str):
        if args.pause and sys.stdin.isatty():
            try:
                input(msg)
            except EOFError:
                pass

    if not args.no_original:
        print("Starting original animation...")
        animate_original_frames(str(base_dir), start_idx=args.start, num_future=args.frames, voxel_size=args.voxel)
        safe_pause("Original animation finished. Press Enter to continue...")

    if not args.no_predicted:
        print("Starting predicted vs actual animation...")
        animate_predicted_frames(str(base_dir), start_idx=args.start, num_future=args.frames,
                                 T_l_to_g_list=T_l_to_g_list, T_4x4_list=T_4x4_list, voxel_size=args.voxel)

