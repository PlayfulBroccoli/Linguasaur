"""Linguasaur - Video to SRT Subtitle Generator."""

import tkinter as tk

from linguasaur.gui import App


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
