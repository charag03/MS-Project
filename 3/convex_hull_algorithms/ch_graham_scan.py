import numpy as np
import preprocess
import time
import math
from functools import cmp_to_key

def build_P1(df) -> np.ndarray: 
    return df[["trip_duration", "passenger_count"]].to_numpy(dtype=np.float64)

def orientation(p0, p1, p2):
    return (p0[0]*(p1[1]-p2[1])) + (p1[0]*(p2[1]-p0[1])) + (p2[0]*(p0[1]-p1[1])) #returns positive if the orientation of (p0, p1, p2) is counter-clockwise, negative if clockwise and 0 if collinear

def graham_scan(pts):
    n = len(pts) 
    if n < 3:
        return []
    
    points = list(map(tuple, pts))
    
    p0 = min(points, key=lambda p: (p[1], p[0]))  #p0 is the (leftmost) point with the lowest y-coordinate

    p0x, p0y = p0
    #sort the points by ascending polar angle with p0
    points_sorted = sorted(points, key = lambda p: (math.atan2(p[1] - p0y, p[0] - p0x), (p[0] - p0x)**2 + (p[1] -p0y)** 2),)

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
    P1_distinct = sorted(set(map(tuple, P1)))
    for n in [len(P1_distinct)//10, len(P1_distinct)//5, len(P1_distinct)//2, len(P1_distinct)]:
            hull, dt = test_graham_scan(P1_distinct[:n])
            print(f"number of points = {n:8d} \tnumber of ch points = {len(hull):3d} \ttime = {dt:10.3f}s \ttime/(n*logn) = {dt/(n*math.log(n)):.3e}")