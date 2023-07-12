import os

from tkinter import Tk     # from tkinter import Tk for Python 3.x
from tkinter.filedialog import askopenfilename



Tk().withdraw() # we don't want a full GUI, so keep the root window from appearing
filename = askopenfilename(filetypes=[("Video Files",".mp4 .avi .mkv")],title='Select pupil video file to analyse') # show an "Open" dialog box and return the path to the selected file
print(filename)

#command = 'py split.py -1  "' + filename + '"'

command = 'py split.py -1 "' + filename + '"'


print(command)

os.system(command)
