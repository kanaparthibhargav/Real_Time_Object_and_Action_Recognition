import tkinter as tk
from tkinter import messagebox

class AlertSystem:
    def __init__(self):
        self.root = tk.Tk()
        self.root.withdraw()  # Hide the main window

    def check_suspicious_activity(self, objects, actions):
        # Analyze objects and actions for suspicious patterns
        return False

    def trigger_alert(self):
        messagebox.showwarning("Alert", "Suspicious activity detected!") 