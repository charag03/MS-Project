import numpy as np
import preprocess
import time
import math
from functools import cmp_to_key

def build_P1(df) -> np.ndarray: 
    return df[["trip_duration", "passenger_count"]].to_numpy(dtype=np.float64)

def orientation(p0, p1, p2):
    return (p0[0]*(p1[1]-p2[1])) + (p1[0]*(p2[1]-p0[1])) + (p2[0]*(p0[1]-p1[1])) #returns positive if the orientation of (p0, p1, p2) is counter-clockwise, negative if clockwise and 0 if collinear

def graham_scan(points):
    n = len(points)
    if n < 3:
        return []
    
    p0 = points[np.lexsort((points[:,0], points[:,1]))][0]  #p0 is the (leftmost) point with the lowest y-coordinate

    #sort the points by ascending polar angle with p0
    rel = points - p0 #get the coordinates of each point's position relative to p0
    angles = np.arctan2(rel[:,1], rel[:,0])
    dist_sq = rel[:,0]**2 + rel[:,1]**2
    order = np.lexsort((dist_sq, angles))
    points_sorted = points[order]

    stack = [points_sorted[0], points_sorted[1]]
    for i in range(2, n):
        while len(stack) > 1 and orientation(stack[-2], stack[-1], points_sorted[i]) <= 0:
            stack.pop() #pop the last point from the stack if we turn clockwise to reach it
        stack.append(points_sorted[i])

    if len(stack) < 3:
        return []

    return stack

def test_graham_scan(points):
    t0 = time.perf_counter()
    hull = graham_scan(points)
    t1 = time.perf_counter()
    return hull, t1 -t0
            

if __name__ == "__main__":
    P1 = build_P1(preprocess.df)

    for n in [10000, 50000, 100000, 500000, len(P1)]:
            hull, dt = test_graham_scan(P1[:n])
            print(f"number of points = {n:8d} \tnumber of ch points = {len(hull):3d} \ttime = {dt:10.3f}s \ttime/(n*logn) = {dt/(n*math.log(n)):.3e}")