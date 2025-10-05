import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# -------------------------------
# Global Parameters
# -------------------------------
TICKERS = ["2330.TW", "2454.TW", "2317.TW", "2882.TW", "2881.TW",
           "6505.TW", "2412.TW", "2303.TW", "AAPL", "MSFT"]

# -------------------------------
# Helper Functions
# -------------------------------
def load_patterns(ticker, mode):
    """Load top10 bullish or bearish pattern"""
    filename = f"{ticker}_top10_bullish.csv" if mode == "Bullish" else f"{ticker}_top10_bearish.csv"
    try:
        df = pd.read_csv(filename)
        return df
    except FileNotFoundError:
        messagebox.showerror("File Not Found", f"❌ Cannot find {filename}\nPlease run the analysis script first.")
        return None

def compute_pattern_feature(ticker, mode, pattern_id):
    """Get pattern features by ID"""
    basefile = f"{ticker}_{'bullish' if mode == 'Bullish' else 'bearish'}_patterns.csv"
    df_all = pd.read_csv(basefile)
    i = int(pattern_id) % len(df_all)
    pat = df_all.iloc[i]
    return pat

def plot_pattern(ax, pat, mode):
    """Plot pattern features"""
    ax.clear()
    names = pat.index.tolist()
    values = pat.values
    colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in values]
    ax.bar(names, values, color=colors)
    ax.set_title(f"{mode} Pattern - Feature Distribution", fontsize=13)
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.tick_params(axis='x', rotation=45)

# -------------------------------
# GUI Class
# -------------------------------
class KLineGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📊 K-Line Pattern Similarity Visualization")
        self.root.geometry("980x640")

        # Stock selector
        self.ticker_var = tk.StringVar(value=TICKERS[0])
        ttk.Label(root, text="Select Stock:", font=("Arial", 12, "bold")).pack(pady=5)
        self.ticker_menu = ttk.Combobox(root, textvariable=self.ticker_var, values=TICKERS, width=20)
        self.ticker_menu.pack()
        self.ticker_menu.bind("<<ComboboxSelected>>", lambda e: self.update_list())

        # Mode selection
        self.mode_var = tk.StringVar(value="Bullish")
        frame_mode = ttk.Frame(root)
        frame_mode.pack(pady=5)
        ttk.Radiobutton(frame_mode, text="Bullish", variable=self.mode_var, value="Bullish", command=self.update_list).pack(side="left", padx=10)
        ttk.Radiobutton(frame_mode, text="Bearish", variable=self.mode_var, value="Bearish", command=self.update_list).pack(side="left", padx=10)

        # Pattern Listbox
        frame_list = ttk.Frame(root)
        frame_list.pack(side="right", fill="y", padx=10, pady=10)
        ttk.Label(frame_list, text="Top 10 Frequent Patterns:", font=("Arial", 12, "bold")).pack()
        self.listbox = tk.Listbox(frame_list, width=45, height=25, font=("Consolas", 10))
        self.listbox.pack()
        self.listbox.bind("<<ListboxSelect>>", self.on_pattern_select)

        # Matplotlib chart area
        self.fig, self.ax = plt.subplots(figsize=(7, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

        # Info label
        self.info_label = ttk.Label(root, text="Pattern statistics will appear here.", font=("Arial", 10))
        self.info_label.pack(pady=5)

        # Initialize
        self.update_list()

    def update_list(self):
        """Update pattern list"""
        ticker = self.ticker_var.get()
        mode = self.mode_var.get()
        df = load_patterns(ticker, mode)
        self.listbox.delete(0, tk.END)
        if df is not None and len(df) > 0:
            self.patterns = df
            for _, row in df.iterrows():
                self.listbox.insert(
                    tk.END,
                    f"ID:{int(row['pattern_id']):3d} | Count:{int(row['count']):3d} | Accuracy:{row['accuracy']:.2f} | Avg Gain:{row['avg_gain']:.2f}%"
                )
        else:
            self.listbox.insert(tk.END, "⚠️ No available patterns found")

    def on_pattern_select(self, event):
        """When a pattern is selected, update the plot"""
        if not self.listbox.curselection():
            return
        idx = self.listbox.curselection()[0]
        ticker = self.ticker_var.get()
        mode = self.mode_var.get()
        row = self.patterns.iloc[idx]

        # Compute average feature
        pat = compute_pattern_feature(ticker, mode, row["pattern_id"])
        plot_pattern(self.ax, pat, mode)
        self.canvas.draw()

        # Update info
        self.info_label.config(
            text=f"Pattern ID: {int(row['pattern_id'])} | Count: {int(row['count'])} | Accuracy: {row['accuracy']:.2f} | Avg Gain: {row['avg_gain']:.2f}%"
        )

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = KLineGUI(root)
    root.mainloop()
