import matplotlib.pyplot as plt
import numpy as np

def plot_trajectory(traj, obstacles, goal):
    xs, ys = zip(*traj)
    plt.figure(figsize=(6,6))
    plt.plot(xs, ys, '-o', label="Trajectory")
    for c,r in obstacles:
        circle = plt.Circle(c, r, color='r', alpha=0.3)
        plt.gca().add_patch(circle)
    plt.scatter(goal[0], goal[1], c='g', label='Goal', s=100)
    plt.title("UAV Trajectory")
    plt.xlabel("X"); plt.ylabel("Y")
    plt.legend(); plt.grid(True)
    plt.show()
