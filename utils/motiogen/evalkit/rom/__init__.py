"""Coordinate-free joint range of motion shared by K and X.

Gold ranges come from OpenSim reference models (forward-kinematics sweeps within each model's own
ranges and constraints) and are stored as sets over anatomical features, not over any one model's
coordinates, so that models with different joint parameterisations can be compared and checked
against the same set.
"""
