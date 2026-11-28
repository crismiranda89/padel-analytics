"""Register any frame of the trim to a reference frame with SIFT + RANSAC homography
(direct, no drift). Players move, so they fall out as outliers."""
import cv2, numpy as np
sift = cv2.SIFT_create(4000)
class Reg:
    def __init__(self, ref_img):
        g = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
        self.kp, self.des = sift.detectAndCompute(g, None); self.m = cv2.BFMatcher()
    def H(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); kp, des = sift.detectAndCompute(g, None)
        if des is None: return None, 0
        mt = [a for a, b in self.m.knnMatch(des, self.des, k=2) if a.distance < 0.75 * b.distance]
        if len(mt) < 30: return None, len(mt)
        src = np.float32([kp[a.queryIdx].pt for a in mt]); dst = np.float32([self.kp[a.trainIdx].pt for a in mt])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        return H, int(inl.sum()) if inl is not None else 0
