"""Command line helper tools"""
import sys


class ProgressBar:
    """Simple progress bar for the command line.

    :author: Andreas Reigber

    Parameters
    ----------

    Returns
    -------

    """

    def __init__(self, message, max, width=60):
        terminal_width = width
        self.message = message.ljust(20)
        if terminal_width < 50:
            self.message = self.message[: terminal_width / 2]
        self.width = terminal_width - len(self.message) - 10
        self.max = max

    def __del__(self):
        print

    def update(self, val):
        """Updates the progress bar to the given value of progress

        Parameters
        ----------
        val :


        Returns
        -------

        """
        percent = float(val) / self.max
        hashes = "#" * int(round(percent * self.width))
        spaces = " " * (self.width - len(hashes))
        retline = "\r"
        sys.stdout.write(
            retline
            + self.message
            + ": [{0}] {1}%".format(hashes + spaces, int(round(percent * 100)))
        )
        sys.stdout.flush()
