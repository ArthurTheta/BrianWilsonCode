"""
This program will find the best fit of a given function to a given set
of data (including errorbars). It prints the results, with uncertainties.
Then it plots the graph and displays it to the screen, and also saves
a copy to a file in the local directory. Below the main graph is a
residuals graph, the difference between the data and the best fit line.
There is also a function which will load data from a file. More convenient.

The first line of the file is ignored (assuming it's the name of the variables).
After that the data file needs to be formatted:
number space number space number space number newline

Do NOT put commas in your data file!! You can use tabs instead of spaces.
The data file should be in the same directory as this python file.
The data should be in the order:
x_data y_data x_uncertainty y_uncertainty
"""

import scipy.optimize as optimize
import numpy as np
import matplotlib.pyplot as plt
from pylab import loadtxt


def load_data(filename):
    data = loadtxt(filename, usecols=(0, 1, 2, 3), skiprows=1, unpack=True)
    return data


def plot_fit(
    my_func,
    xdata,
    ydata,
    xerror=None,
    yerror=None,
    init_guess=None,
    font_size=14,
    xlabel="Time (s)",
    ylabel="Amplitude (rad)",
    title="Period of the Pendulum for Varying Initial Angles"
):
    plt.rcParams.update({'font.size': font_size})
    plt.rcParams['figure.figsize'] = (10, 9)

    # Fit curve to data
    popt, pcov = optimize.curve_fit(
        my_func, xdata, ydata,
        sigma=yerror,
        p0=init_guess,
        absolute_sigma=True
    )

    # Extract uncertainties from covariance matrix
    puncert = np.sqrt(np.diagonal(pcov))

    print("Best fit parameters, with uncertainties (not rounded):")
    for i in range(len(popt)):
        print(popt[i], "+/-", puncert[i])

    # Generate smooth curve
    start = min(xdata)
    stop = max(xdata)
    xs = np.arange(start, stop, (stop - start) / 1000)
    curve = my_func(xs, *popt)

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [2, 1]})

    # Plot data with error bars
    ax1.errorbar(
        xdata, ydata,
        yerr=yerror, xerr=xerror,
        fmt=".", label="data", color="black"
    )

    # Plot best fit curve
    ax1.plot(xs, curve, label="best fit", color="black")
    ax1.legend(loc='upper right')
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)

    # Residuals
    residual = ydata - my_func(xdata, *popt)
    ax2.errorbar(
        xdata, residual,
        yerr=yerror, xerr=xerror,
        fmt=".", color="black"
    )
    ax2.axhline(y=0, color="black")
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Residuals")

    fig.tight_layout()
    plt.show()
    fig.savefig("PvI2")

    return None