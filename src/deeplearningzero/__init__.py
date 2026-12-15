import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    x = np.arange(0.0, 6.0, 0.1)
    print(x)
    sin = np.sin(x)
    cos = np.cos(x)
    _ = plt.plot(x, sin)
    _ = plt.plot(x, cos)
    plt.show()
