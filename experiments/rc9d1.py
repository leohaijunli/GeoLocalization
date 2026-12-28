"""LTC water, only change the start of tracked PnP updates, never the refit window."""
START = {'d1a':2., 'd1b':1., 'd1c':.1, 'd1d':.1, 'c0':4.}


def weight_at(name, time, window):
    start = START[name]
    # The first 0.1 s pair belongs to velocity initialization. Do not reuse it.
    if time <= start:
        return 0.
    if name == 'd1d' and time < window:
        return (time-start)/(window-start)
    return 1.


if __name__ == '__main__':
    import argparse
    from experiments.rc9a3 import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',nargs='+',choices=START,default=list(START))
    for group in parser.parse_args().groups:
        print('LTC trial',group,flush=True)
        run(30,'fixed',31,group)
