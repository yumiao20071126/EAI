"""Learning library: expert-labelled data collection, chunked BC, DAgger, closed-loop evaluation.

Usage (from /home/qhhu/yushi/proj):  python -m learn.<collect|train|evaluate|dagger> --help
"""


def __getattr__(name):  # lazy imports keep `import learn` cheap (no torch) for worker processes
    if name == "LearnedPolicy":
        from learn.policy import LearnedPolicy
        return LearnedPolicy
    raise AttributeError(name)
