"""Fit the same line twice: once by formula, once by gradient descent.

    python examples/foundations/closed_form.py

Three orders with 1, 2 and 3 items took 3, 3 and 6 minutes to pack. Standard library only.
"""
ITEMS, MINUTES = [1.0, 2.0, 3.0], [3.0, 3.0, 6.0]


def least_squares(xs, ys):
    """The exact best slope and intercept for squared error. No learning rate, no steps."""
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum((x - mean_x) ** 2 for x in xs)
    return slope, mean_y - slope * mean_x


def gradient_descent(xs, ys, lr, steps):
    slope = intercept = 0.0
    for _ in range(steps):
        errors = [slope * x + intercept - y for x, y in zip(xs, ys)]
        slope, intercept = (slope - lr * 2 * sum(e * x for e, x in zip(errors, xs)) / len(xs),
                            intercept - lr * 2 * sum(errors) / len(xs))
    return slope, intercept


if __name__ == "__main__":
    print("formula             slope {:.4f}  intercept {:.4f}".format(*least_squares(ITEMS, MINUTES)))
    for steps in (10, 100, 1000):
        print(f"descent, {steps:>4} steps ", "slope {:.4f}  intercept {:.4f}".format(*gradient_descent(ITEMS, MINUTES, 0.1, steps)))
