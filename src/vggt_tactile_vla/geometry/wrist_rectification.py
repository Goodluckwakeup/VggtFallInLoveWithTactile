"""共享腕部鱼眼校正；输出再交给两个主干各自的预处理。"""
import numpy as np


class WristRectifier:
    """OpenCV Kannala–Brandt 输入，输出同方向针孔视图。

    输出 K 和 (宽,高) 必须显式提供，不在此默认裁剪视野。
    使用数据中的 fisheye_camera_matrix，而非未经核对的其他 intrinsic。
    """

    def __init__(self, camera_matrix, distortion, output_intrinsics, output_size,
                 *, distortion_model):
        import cv2
        if distortion_model != "opencv_fisheye_kannala_brandt":
            raise ValueError("unsupported fisheye distortion model")
        k = np.asarray(camera_matrix, dtype=np.float64)
        d = np.asarray(distortion, dtype=np.float64).reshape(-1)
        new_k = np.asarray(output_intrinsics, dtype=np.float64)
        if k.shape != (3, 3) or new_k.shape != (3, 3) or d.shape != (4,):
            raise ValueError("expected two 3x3 matrices and four distortion coefficients")
        if not all(np.isfinite(x).all() for x in (k, d, new_k)):
            raise ValueError("calibration must be finite")
        if len(output_size) != 2 or any(type(x) is not int or x <= 0 for x in output_size):
            raise ValueError("output_size must be positive integer (width,height)")
        if any(x[0, 0] <= 0 or x[1, 1] <= 0 for x in (k, new_k)):
            raise ValueError("focal lengths must be positive")
        self.intrinsics = new_k.copy()
        # R=I 保持相机轴不变；故原逐帧腕部外参仍适用。
        self.map_x, self.map_y = cv2.fisheye.initUndistortRectifyMap(
            k, d, np.eye(3), new_k, tuple(output_size), cv2.CV_32FC1)

    def __call__(self, rgb, source_valid):
        import cv2
        rgb = np.asarray(rgb)
        source_valid = np.asarray(source_valid)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be H,W,3 uint8")
        if source_valid.shape != rgb.shape[:2] or source_valid.dtype != np.bool_:
            raise ValueError("source_valid must be H,W bool")
        image = cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # 用同一插值映射有效区域，仅保留全部插值贡献都有效的输出像素。
        coverage = cv2.remap(source_valid.astype(np.float32), self.map_x, self.map_y,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = coverage >= 1.0 - 1e-6
        image[~valid] = 0
        return {"rgb": image, "intrinsics": self.intrinsics.copy(), "valid_pixels": valid}
