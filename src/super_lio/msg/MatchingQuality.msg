# One attempted tracking update, stamped at scan end, before map/pose validation.
std_msgs/Header header
uint32 raw_points
uint32 filtered_points
uint32 downsampled_points
uint32 matched_points
float64 match_ratio
uint32 iteration_count

# Last linearization, point-to-plane metres. NaN when no matches.
float64 residual_mean_abs
float64 residual_rmse
float64 residual_std

# Mean LiDAR-only J^T J, rotation columns divided by rotation_scale_m.
# Coordinates: local IMU rotation then world translation. Ascending eigenvalues.
# Matrices row-major, each eigenvector is a column. Singular condition = +Inf.
float64 rotation_scale_m
float64[6] eigenvalues
float64[36] eigenvectors
float64 condition_number

# Posterior IMU pose covariance (unscaled rad, m), same order, row-major.
# Joint filter correction from propagated state, including non-LiDAR constraints.
float64[36] pose_covariance
float64[3] correction_xyz
float64[3] correction_rotation_vector

# NaN when unavailable. Innovation norm in m/s, absolute yaw-rate error in rad/s.
bool wheel_fresh
float64 wheel_innovation
float64 yaw_rate_error
bool wheel_accepted
bool zupt_active
