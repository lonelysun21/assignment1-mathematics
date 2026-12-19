import math


# P1
def p1_f(x):
    return x**3 - 7*x**2 + 20*x - 24


def p1_g(x):
    return x - p1_f(x) / 5


def p1_df(x):
    return 3*x**2 - 14*x + 20


# P2
def p2_f(x):
    return math.exp(-x) - 5*x


def p2_g(x):
    return math.exp(-x) / 5


def p2_df(x):
    return -math.exp(-x) - 5


# P3
def p3_f(x):
    return (x - 5)**3


def p3_g(x):
    return x - p3_f(x)


def p3_df(x):
    return 3*(x - 5)**2


# P4
def p4_f(x):
    return math.atan(x - 2)


def p4_g(x):
    return x - p4_f(x)


def p4_df(x):
    return 1 / (1 + (x - 2)**2)


PROBLEMS = {
    "P1": {
        "f": p1_f,
        "g": p1_g,
        "df": p1_df,
        "interval": (1.5, 5),
        "x0": 4.2,
        "d": 5,
        "extra_muller": (4, 5, 6),
    },

    "P2": {
        "f": p2_f,
        "g": p2_g,
        "df": p2_df,
        "interval": (0, 1),
        "x0": 0.5,
    },

    "P3": {
        "f": p3_f,
        "g": p3_g,
        "df": p3_df,
        "interval": (4, 6.5),
        "x0": 6.5,
    },

    "P4": {
        "f": p4_f,
        "g": p4_g,
        "df": p4_df,
        "interval": (-2, 8),
        "x0": 0,
    },
}