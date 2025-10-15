import os
import subprocess
import sys
import json
import numpy as np
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
from datetime import datetime
from results import load_actual_results  # ✅ Added import

class MusicClassificationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Music Genre Classification - CNN + Classical Algorithms")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.is_running = False
        self.results = {
            'preprocessing': {'status': 'pending', 'time': 0},
            'baseline': {'status': 'pending', 'time': 0},
            'cnn': {'status': 'pending', 'time': 0},
            'combined': {'status': 'pending', 'time': 0}
        }
        
        self.setup_ui()
        self.check_prerequisites()
    
    def setup_ui(self):
        """Setup the GUI layout."""
        
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill='x', pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🎵 Music Genre Classification Pipeline",
            font=('Arial', 24, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        subtitle_label = tk.Label(
            title_frame,
            text="Combining CNN and Classical Algorithms",
            font=('Arial', 12),
            bg='#2c3e50',
            fg='#ecf0f1'
        )
        subtitle_label.pack()
        
        # Main container
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - Pipeline Status
        left_panel = tk.Frame(main_container, bg='white', relief='raised', borderwidth=2)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        status_title = tk.Label(
            left_panel,
            text="Pipeline Status",
            font=('Arial', 16, 'bold'),
            bg='white'
        )
        status_title.pack(pady=10)
        
        self.status_frame = tk.Frame(left_panel, bg='white')
        self.status_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Right panel - Console Output
        right_panel = tk.Frame(main_container, bg='white', relief='raised', borderwidth=2)
        right_panel.pack(side='right', fill='both', expand=True)
        
        console_title = tk.Label(
            right_panel,
            text="Console Output",
            font=('Arial', 16, 'bold'),
            bg='white'
        )
        console_title.pack(pady=10)
        
        self.console = scrolledtext.ScrolledText(
            right_panel,
            wrap=tk.WORD,
            width=60,
            height=30,
            font=('Courier', 9),
            bg='#1e1e1e',
            fg='#00ff00'
        )
        self.console.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        
        # Bottom panel - Control buttons
        bottom_panel = tk.Frame(self.root, bg='#f0f0f0')
        bottom_panel.pack(fill='x', padx=20, pady=(0, 20))
        
        self.run_button = tk.Button(
            bottom_panel,
            text="▶ Run Full Pipeline",
            command=self.run_pipeline,
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2'
        )
        self.run_button.pack(side='left', padx=5)
        
        self.view_results_button = tk.Button(
            bottom_panel,
            text="📊 View Results",
            command=self.show_results_window,
            font=('Arial', 12, 'bold'),
            bg='#3498db',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2',
            state='disabled'
        )
        self.view_results_button.pack(side='left', padx=5)
        
        self.clear_button = tk.Button(
            bottom_panel,
            text="🗑 Clear Console",
            command=self.clear_console,
            font=('Arial', 12),
            bg='#95a5a6',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2'
        )
        self.clear_button.pack(side='left', padx=5)
        
        # Setup status indicators
        self.setup_status_indicators()
    
    def setup_status_indicators(self):
        """Create status indicators for each pipeline step."""
        
        steps = [
            ("1. Data Preprocessing", "preprocessing"),
            ("2. Baseline Classical Algorithms", "baseline"),
            ("3. Dilated CNN Training", "cnn"),
            ("4. Combined Models (CNN + Classical)", "combined")
        ]
        
        self.status_widgets = {}
        
        for i, (label, key) in enumerate(steps):
            frame = tk.Frame(self.status_frame, bg='white', relief='solid', borderwidth=1)
            frame.pack(fill='x', pady=5, padx=10)
            
            step_label = tk.Label(
                frame,
                text=label,
                font=('Arial', 11, 'bold'),
                bg='white',
                anchor='w'
            )
            step_label.pack(side='left', padx=10, pady=10)
            
            status_label = tk.Label(
                frame,
                text="⏳ Pending",
                font=('Arial', 10),
                bg='white',
                fg='#95a5a6'
            )
            status_label.pack(side='right', padx=10, pady=10)
            
            self.status_widgets[key] = {
                'frame': frame,
                'status_label': status_label
            }
    
    def check_prerequisites(self):
        """Check if dataset and files exist."""
        self.log("Checking prerequisites...")
        
        if not os.path.exists("genere_dataset/genres_original"):
            self.log("❌ GTZAN dataset not found in genere_dataset/genres_original/", 'error')
            messagebox.showwarning(
                "Dataset Missing",
                "GTZAN dataset not found!\n\nPlease check:\ngenere_dataset/genres_original/"
            )
        else:
            self.log("✓ Dataset found", 'success')
        
        if os.path.exists("data.json"):
            self.log("✓ Preprocessed data exists", 'success')
            self.update_status('preprocessing', 'complete')
        
        if os.path.exists("best_dcnn_model.keras"):
            self.log("✓ Trained CNN model exists", 'success')
            self.update_status('cnn', 'complete')
    
    def log(self, message, level='info'):
        """Log message to console."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        if level == 'error':
            prefix = "❌"
        elif level == 'success':
            prefix = "✓"
        elif level == 'warning':
            prefix = "⚠"
        else:
            prefix = "ℹ"
        
        self.console.insert(tk.END, f"[{timestamp}] {prefix} {message}\n")
        self.console.see(tk.END)
        self.root.update()
    
    def clear_console(self):
        self.console.delete(1.0, tk.END)
    
    def update_status(self, step, status, time=None):
        if step not in self.status_widgets:
            return
        widget = self.status_widgets[step]
        
        if status == 'running':
            widget['status_label'].config(text="⏳ Running...", fg='#f39c12')
            widget['frame'].config(bg='#fff8dc')
        elif status == 'complete':
            time_str = f" ({time:.1f}s)" if time else ""
            widget['status_label'].config(text=f"✓ Complete{time_str}", fg='#27ae60')
            widget['frame'].config(bg='#d5f4e6')
        elif status == 'error':
            widget['status_label'].config(text="❌ Error", fg='#e74c3c')
            widget['frame'].config(bg='#fadbd8')
        
        self.results[step]['status'] = status
        if time:
            self.results[step]['time'] = time
    
    def run_script(self, script_name, step_key):
        import time
        start_time = time.time()
        self.log(f"\n{'='*60}", 'info')
        self.log(f"Running: {script_name}", 'info')
        self.log(f"{'='*60}", 'info')
        self.update_status(step_key, 'running')
        
        try:
            process = subprocess.Popen(
                [sys.executable, script_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                self.console.insert(tk.END, line)
                self.console.see(tk.END)
                self.root.update()
            
            process.wait()
            elapsed_time = time.time() - start_time
            
            if process.returncode == 0:
                self.log(f"\n✓ {script_name} completed successfully!", 'success')
                self.update_status(step_key, 'complete', elapsed_time)
            else:
                self.log(f"\n❌ Error running {script_name}", 'error')
                self.update_status(step_key, 'error')
                return False
            
        except Exception as e:
            self.log(f"\n❌ Exception: {str(e)}", 'error')
            self.update_status(step_key, 'error')
            return False
        
        return True
    
    def run_pipeline(self):
        if self.is_running:
            messagebox.showwarning("Already Running", "Pipeline is already running!")
            return
        
        self.is_running = True
        self.run_button.config(state='disabled')
        self.view_results_button.config(state='disabled')
        
        def pipeline_thread():
            try:
                self.log("\n🚀 Starting Full Pipeline...", 'success')
                self.log("="*60, 'info')
                
                if not os.path.exists("data.json"):
                    if not self.run_script("preprocess_data.py", "preprocessing"):
                        return
                else:
                    self.log("✓ data.json exists, skipping preprocessing", 'success')
                    self.update_status('preprocessing', 'complete')
                
                if not self.run_script("classical_baseline.py", "baseline"):
                    return
                
                if not os.path.exists("cnn_features.npz"):
                    if not self.run_script("dilated_cnn.py", "cnn"):
                        return
                else:
                    self.log("✓ cnn_features.npz exists, skipping CNN training", 'success')
                    self.update_status('cnn', 'complete')
                
                if not self.run_script("combined_model.py", "combined"):
                    return
                
                self.log("\n" + "="*60, 'success')
                self.log("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!", 'success')
                self.log("="*60, 'success')
                
                self.view_results_button.config(state='normal')
                
                messagebox.showinfo(
                    "Success!",
                    "Pipeline completed successfully!\n\nClick 'View Results' to see the analysis."
                )
                
            except Exception as e:
                self.log(f"\n❌ Pipeline error: {str(e)}", 'error')
                messagebox.showerror("Error", f"Pipeline failed:\n{str(e)}")
            
            finally:
                self.is_running = False
                self.run_button.config(state='normal')
        
        thread = threading.Thread(target=pipeline_thread)
        thread.daemon = True
        thread.start()
    
    def show_results_window(self):
        results_window = tk.Toplevel(self.root)
        results_window.title("Experiment Results")
        results_window.geometry("1000x700")
        results_window.configure(bg='white')
        
        title = tk.Label(
            results_window,
            text="📊 Experiment Results Summary",
            font=('Arial', 20, 'bold'),
            bg='white'
        )
        title.pack(pady=20)
        
        notebook = ttk.Notebook(results_window)
        notebook.pack(fill='both', expand=True, padx=20, pady=(0, 20))
        
        # --- Tab 1: Actual Results + Summary ---
        summary_frame = tk.Frame(notebook, bg='white')
        notebook.add(summary_frame, text="Actual Results")
        
        summary_text = scrolledtext.ScrolledText(
            summary_frame,
            wrap=tk.WORD,
            font=('Courier', 10),
            bg='#f8f9fa'
        )
        summary_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Display actual results from your function
        summary_text.insert(tk.END, "\n[ Loading Actual Model Results... ]\n\n")
        summary_text.update()
        try:
            import io
            buffer = io.StringIO()
            old_stdout = sys.stdout
            sys.stdout = buffer
            load_actual_results()  # ✅ Show your printed metrics
            sys.stdout = old_stdout
            summary_text.insert(tk.END, buffer.getvalue())
            summary_text.see(tk.END)
        except Exception as e:
            summary_text.insert(tk.END, f"\n❌ Error displaying actual results: {str(e)}\n")
        finally:
            sys.stdout = old_stdout
        
        summary_text.config(state='disabled')
        
        # --- Tab 2: Visualizations ---
        viz_frame = tk.Frame(notebook, bg='white')
        notebook.add(viz_frame, text="Visualizations")
        self.display_visualizations(viz_frame)
    
    def display_visualizations(self, parent_frame):
        viz_files = [
            ("training_history.png", "CNN Training History"),
            ("dcnn_confusion_matrix.png", "CNN Confusion Matrix"),
            ("3d_visualization_DCNN_Layer_1.png", "3D PCA - Layer 1 Features"),
            ("3d_visualization_DCNN_Layer_2.png", "3D PCA - Layer 2 Features"),
            ("combined_confusion_matrices.png", "Combined Models Comparison"),
            ("confusion_matrix_LR_PCA-50.png", "LR Baseline Confusion Matrix"),
            ("confusion_matrix_RF_PCA-50.png", "RF Baseline Confusion Matrix")
        ]
        
        info_label = tk.Label(
            parent_frame,
            text="Generated Visualizations:",
            font=('Arial', 14, 'bold'),
            bg='white'
        )
        info_label.pack(pady=10)
        
        viz_list = tk.Frame(parent_frame, bg='white')
        viz_list.pack(fill='both', expand=True, padx=20, pady=10)
        
        for filename, description in viz_files:
            if os.path.exists(filename):
                frame = tk.Frame(viz_list, bg='#e8f5e9', relief='solid', borderwidth=1)
                frame.pack(fill='x', pady=5)
                
                label = tk.Label(
                    frame,
                    text=f"✓ {description}",
                    font=('Arial', 11),
                    bg='#e8f5e9',
                    anchor='w'
                )
                label.pack(side='left', padx=10, pady=8)
                
                open_btn = tk.Button(
                    frame,
                    text="Open",
                    command=lambda f=filename: os.startfile(f) if os.name == 'nt' else os.system(f'open {f}'),
                    bg='#4caf50',
                    fg='white',
                    cursor='hand2'
                )
                open_btn.pack(side='right', padx=10)
            else:
                frame = tk.Frame(viz_list, bg='#ffebee', relief='solid', borderwidth=1)
                frame.pack(fill='x', pady=5)
                
                label = tk.Label(
                    frame,
                    text=f"⏳ {description} (not generated yet)",
                    font=('Arial', 11),
                    bg='#ffebee',
                    anchor='w',
                    fg='#666'
                )
                label.pack(side='left', padx=10, pady=8)

def main():
    root = tk.Tk()
    app = MusicClassificationGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
