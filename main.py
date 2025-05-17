import sys
from PyQt6.QtWidgets import QApplication
from views.main_window import VideoAnnotatorWindow

def main():
    app = QApplication(sys.argv)
    window = VideoAnnotatorWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()