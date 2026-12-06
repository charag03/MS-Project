import numpy as np
import preprocess
import time
import math

def build_P1(df) -> np.ndarray: 
    return df[["trip_duration", "passenger_count"]].to_numpy(dtype=np.float64)

def cross(a, b, c):
    return (b[0] - a[0])*(c[1] - a[1]) - (b[1] - a[1])*(c[0] - a[0])

def is_smaller(a, b):
    return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1])

def andrews_algorithm(pts):
    n = len(pts)
    if n < 3:
        return []
    
    points = list(map(tuple, pts))

    hull = set();
    for i in range(n):
        for j in range(i + 1, n):
            pos = 0
            neg = 0
            low = i
            high = j

            if is_smaller(points[j], points[i]):
                low = j
                high = i

            for k in range(n):
                if k == i or k == j:
                    continue

                c = cross(points[i], points[j], points[k])
                if c > 0:
                    pos += 1
                elif c < 0:
                    neg += 1
                else:
                    if is_smaller(points[k], points[low]):
                        low = k
                    if is_smaller(points[high], points[k]):
                        high = k

            if pos > 0 and neg > 0:
                continue

            hull.add(low)
            hull.add(high)
    
    if len(hull) < 3:
        return []

    return [points[idx] for idx in hull]

def test_andrews_algorithm(points):
    t0 = time.perf_counter()
    hull = andrews_algorithm(points)
    t1 = time.perf_counter()
    return hull, t1 -t0



if __name__ == "__main__":
    P1 = build_P1(preprocess.df)
    for n in [10000, 50000, 100000, 500000, len(P1)]:
        hull, dt = test_andrews_algorithm(P1[:n])
        print(f"number of points = {n:8d} \tnumber of ch points = {len(hull):3d} \ttime = {dt:10.3f}s \ttime/(n*logn) = {dt/(n*math.log(n)):.3e}")
    
    points = [[-2, 1], [4, 4], [1, -2], [1, 1], [2, 1]]
    res, dt = test_andrews_algorithm(points)
    print(res)
