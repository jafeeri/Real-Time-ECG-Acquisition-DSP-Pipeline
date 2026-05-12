"""Entry point — `python -m src.main` from the project root."""

import sys
from PyQt5 import QtWidgets

from src.gui.dashboard import Dashboard


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = Dashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
