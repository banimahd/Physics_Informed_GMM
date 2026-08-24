import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import torch
import torch.nn as nn
import os
import scipy.io
import warnings

warnings.filterwarnings('ignore')


class PINNModel(nn.Module):
    def __init__(self):
        super(PINNModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 95), nn.Tanh(),
            nn.Linear(95, 95), nn.Tanh(),
            nn.Linear(95, 95), nn.Tanh(),
            nn.Linear(95, 95), nn.Tanh(),
            nn.Linear(95, 20)
        )

    def forward(self, x):
        return self.network(x)


def load_models_from_mat(weights_file):
    try:
        data = scipy.io.loadmat(weights_file)
        weights_var = None
        for key in data.keys():
            if 'weights' in key.lower():
                weights_var = key
                break
        if weights_var is None:
            return None
        weights_cell = data[weights_var]
        models = []
        for i in range(weights_cell.shape[0]):
            model_struct = weights_cell[i, 0]
            if not isinstance(model_struct, np.ndarray) or model_struct.size == 0:
                continue
            try:
                model = PINNModel()
                state_dict = {}
                for layer_idx in range(1, 6):
                    weight_field = f'fc{layer_idx}_Weights'
                    bias_field = f'fc{layer_idx}_Bias'
                    if weight_field in model_struct.dtype.names and bias_field in model_struct.dtype.names:
                        W_obj = model_struct[weight_field]
                        B_obj = model_struct[bias_field]
                        if W_obj.shape == (1, 1) and B_obj.shape == (1, 1):
                            W = W_obj[0, 0]
                            B = B_obj[0, 0]
                            if isinstance(W, np.ndarray) and isinstance(B, np.ndarray):
                                layer_idx_net = (layer_idx - 1) * 2
                                if len(W.shape) == 2:
                                    if len(B.shape) > 1:
                                        B = B.flatten()
                                    state_dict[f'network.{layer_idx_net}.weight'] = torch.tensor(W, dtype=torch.float32)
                                    state_dict[f'network.{layer_idx_net}.bias'] = torch.tensor(B, dtype=torch.float32)
                if state_dict:
                    model.load_state_dict(state_dict, strict=False)
                    model.eval()
                    models.append(model)
            except:
                continue
        return models if models else None
    except:
        return None


def load_pinn_models():
    print("=" * 60)
    print("Loading PINN Models")
    print("=" * 60)
    params_asb14 = load_models_from_mat('weights_asb14.mat')
    if params_asb14 is None or len(params_asb14) == 0:
        params_asb14 = [PINNModel() for _ in range(10)]
    else:
        print(f"Loaded {len(params_asb14)} ASB14 models")
    params_kaah15 = load_models_from_mat('weights_kaah15.mat')
    if params_kaah15 is None or len(params_kaah15) == 0:
        params_kaah15 = [PINNModel() for _ in range(10)]
    else:
        print(f"Loaded {len(params_kaah15)} KAAH15 models")
    return params_asb14, params_kaah15


def call_back_excel(mw, vs30, rjb, fm, params_asb14, params_kaah15):
    inputs = np.array([fm, mw, rjb, vs30], dtype=np.float32).reshape(1, -1)
    inputs_tensor = torch.tensor(inputs)
    pre_asb14 = np.zeros(20)
    count_asb14 = 0
    for model in params_asb14:
        try:
            with torch.no_grad():
                output = model(inputs_tensor).numpy().flatten()
                pre_asb14 += output
                count_asb14 += 1
        except:
            continue
    if count_asb14 > 0:
        pre_asb14 = pre_asb14 / count_asb14
    pre_kaah15 = np.zeros(20)
    count_kaah15 = 0
    for model in params_kaah15:
        try:
            with torch.no_grad():
                output = model(inputs_tensor).numpy().flatten()
                pre_kaah15 += output
                count_kaah15 += 1
        except:
            continue
    if count_kaah15 > 0:
        pre_kaah15 = pre_kaah15 / count_kaah15
    pga_asb14 = round(np.exp(pre_asb14[0]) * 986, 3)
    pgv_asb14 = round(np.exp(pre_asb14[1]), 3)
    pga_kaah15 = round(np.exp(pre_kaah15[0]) * 986, 3)
    pgv_kaah15 = round(np.exp(pre_kaah15[1]), 3)
    psas_asb14 = [round(np.exp(pre_asb14[i]) * 986, 5) for i in range(2, 20)]
    psas_kaah15 = [round(np.exp(pre_kaah15[i]) * 986, 5) for i in range(2, 20)]
    output_asb14 = np.array([pga_asb14, pgv_asb14] + psas_asb14)
    output_kaah15 = np.array([pga_kaah15, pgv_kaah15] + psas_kaah15)
    return output_asb14, output_kaah15


def plot_data(ax, outputs_asb14, outputs_kaah15):
    periods = np.array([0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
                        0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4])
    y_asb14 = np.array(outputs_asb14[2:20])
    y_kaah15 = np.array(outputs_kaah15[2:20])

    y_asb14 = np.maximum(y_asb14, 1e-10)
    y_kaah15 = np.maximum(y_kaah15, 1e-10)

    ax.clear()
    ax.loglog(periods, y_asb14, 'b-', linewidth=2.5, label='PINN_ASB14')
    ax.loglog(periods, y_kaah15, 'r-', linewidth=2.5, label='PINN_KAAH15')
    ax.legend(loc='best', frameon=False, fontsize=12)

    # PSa and T in bold italic, units normal
    ax.set_xlabel('$\it{T}$ (s)', fontsize=18, fontweight='bold')
    ax.set_ylabel('$\it\{PSa}$ (cm/s²)', fontsize=18, fontweight='bold')

    ax.set_xticks([0.03, 0.1, 1, 4])
    ax.set_xticklabels(['0.03', '0.1', '1', '4'], fontsize=14)
    ax.set_xlim(0.03, 4)

    all_values = np.concatenate([y_asb14, y_kaah15])
    all_values = all_values[all_values > 1e-10]
    if len(all_values) > 0:
        min_val = np.min(all_values) * 0.8
        max_val = np.max(all_values) * 1.5
        ax.set_ylim(min_val, max_val)
    else:
        ax.set_ylim(1e-4, 10)

    ax.grid(True, which='both', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.tick_params(labelsize=14)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_facecolor('#f8f9fa')


class PINNApp:
    def __init__(self, root, params_asb14, params_kaah15):
        self.root = root
        self.root.title("Physics-informed GMM")
        self.root.geometry("1050x870")
        self.root.minsize(1000, 820)
        self.root.configure(bg='#f0f2f5')
        self.params_asb14 = params_asb14
        self.params_kaah15 = params_kaah15
        self.mw = tk.DoubleVar(value=4.0)
        self.rjb = tk.DoubleVar(value=200.0)
        self.vs30 = tk.DoubleVar(value=360.0)
        self.fm_str = tk.StringVar(value='Reverse')
        self.pga_asb14 = tk.DoubleVar(value=0)
        self.pgv_asb14 = tk.DoubleVar(value=0)
        self.pga_kaah15 = tk.DoubleVar(value=0)
        self.pgv_kaah15 = tk.DoubleVar(value=0)
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.create_widgets()

    def create_widgets(self):
        main = tk.Frame(self.root, bg='#f0f2f5')
        main.pack(fill='both', expand=True, padx=15, pady=10)

        top_frame = tk.Frame(main, bg='#f0f2f5')
        top_frame.pack(fill='x', pady=(0, 10))

        # ===== INPUT FRAME =====
        in_frame = tk.LabelFrame(top_frame, text=" INPUTS ", font=('Arial', 12, 'bold'),
                                 bg='#f0f2f5', fg='#2c3e50', padx=15, pady=10)
        in_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))

        f0 = tk.Frame(in_frame, bg='#f0f2f5')
        f0.grid(row=0, column=0, columnspan=3, sticky='w', pady=3)
        tk.Label(f0, text="Mw", font=('Arial', 14, 'bold'), bg='#f0f2f5', width=6, anchor='w').pack(side='left')
        tk.Entry(f0, textvariable=self.mw, width=10, font=('Arial', 12), bd=2, relief='groove').pack(side='left',
                                                                                                     padx=5)
        tk.Label(f0, text="(4.0-7.8)", font=('Arial', 9), bg='#f0f2f5', fg='#555').pack(side='left', padx=5)

        f1 = tk.Frame(in_frame, bg='#f0f2f5')
        f1.grid(row=1, column=0, columnspan=3, sticky='w', pady=3)
        tk.Label(f1, text="RJB", font=('Arial', 14, 'bold'), bg='#f0f2f5', width=6, anchor='w').pack(side='left')
        tk.Entry(f1, textvariable=self.rjb, width=10, font=('Arial', 12), bd=2, relief='groove').pack(side='left',
                                                                                                      padx=5)
        tk.Label(f1, text="(0.1-200)", font=('Arial', 9), bg='#f0f2f5', fg='#555').pack(side='left', padx=5)

        f2 = tk.Frame(in_frame, bg='#f0f2f5')
        f2.grid(row=2, column=0, columnspan=3, sticky='w', pady=3)
        tk.Label(f2, text="VS30", font=('Arial', 14, 'bold'), bg='#f0f2f5', width=6, anchor='w').pack(side='left')
        tk.Entry(f2, textvariable=self.vs30, width=10, font=('Arial', 12), bd=2, relief='groove').pack(side='left',
                                                                                                       padx=5)
        tk.Label(f2, text="(131-1380)", font=('Arial', 9), bg='#f0f2f5', fg='#555').pack(side='left', padx=5)

        f3 = tk.Frame(in_frame, bg='#f0f2f5')
        f3.grid(row=3, column=0, columnspan=3, sticky='w', pady=3)
        tk.Label(f3, text="FM", font=('Arial', 14, 'bold'), bg='#f0f2f5', width=6, anchor='w').pack(side='left')
        cb = ttk.Combobox(f3, textvariable=self.fm_str, width=10, font=('Arial', 12))
        cb['values'] = ['Normal', 'Reverse', 'Strike Slip']
        cb.current(1)
        cb.pack(side='left', padx=5)
        tk.Label(f3, text="", font=('Arial', 9), bg='#f0f2f5', width=10).pack(side='left')
        tk.Button(f3, text="Plot", command=self.plot_callback,
                  font=('Arial', 12, 'bold'), bg='#2196F3', fg='white',
                  width=10, height=1, relief='raised', bd=2, cursor='hand2').pack(side='right', padx=5)

        # ===== OUTPUT FRAME =====
        out_frame = tk.LabelFrame(top_frame, text=" OUTPUTS ", font=('Arial', 12, 'bold'),
                                  bg='#f0f2f5', fg='#2c3e50', padx=15, pady=8)
        out_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))

        asb = tk.Frame(out_frame, bg='#f0f2f5', relief='groove', bd=1)
        asb.pack(fill='x', padx=3, pady=2)
        tk.Label(asb, text="PINN_ASB14", font=('Arial', 14, 'bold'), fg='#1565C0', bg='#f0f2f5').pack(pady=2)
        p1 = tk.Frame(asb, bg='#f0f2f5')
        p1.pack(pady=2)
        tk.Label(p1, text="PGA:", font=('Arial', 12, 'bold'), bg='#f0f2f5').pack(side='left', padx=10)
        tk.Entry(p1, textvariable=self.pga_asb14, width=12, font=('Arial', 12), bd=2,
                 relief='groove', state='readonly', readonlybackground='#e3f2fd').pack(side='left', padx=5)
        tk.Label(p1, text="PGV:", font=('Arial', 12, 'bold'), bg='#f0f2f5').pack(side='left', padx=20)
        tk.Entry(p1, textvariable=self.pgv_asb14, width=12, font=('Arial', 12), bd=2,
                 relief='groove', state='readonly', readonlybackground='#e3f2fd').pack(side='left', padx=5)

        kah = tk.Frame(out_frame, bg='#f0f2f5', relief='groove', bd=1)
        kah.pack(fill='x', padx=3, pady=2)
        tk.Label(kah, text="PINN_KAAH15", font=('Arial', 14, 'bold'), fg='#C62828', bg='#f0f2f5').pack(pady=2)
        p3 = tk.Frame(kah, bg='#f0f2f5')
        p3.pack(pady=2)
        tk.Label(p3, text="PGA:", font=('Arial', 12, 'bold'), bg='#f0f2f5').pack(side='left', padx=10)
        tk.Entry(p3, textvariable=self.pga_kaah15, width=12, font=('Arial', 12), bd=2,
                 relief='groove', state='readonly', readonlybackground='#ffebee').pack(side='left', padx=5)
        tk.Label(p3, text="PGV:", font=('Arial', 12, 'bold'), bg='#f0f2f5').pack(side='left', padx=20)
        tk.Entry(p3, textvariable=self.pgv_kaah15, width=12, font=('Arial', 12), bd=2,
                 relief='groove', state='readonly', readonlybackground='#ffebee').pack(side='left', padx=5)

        # ===== EXCEL PROCESSOR FRAME =====
        file_frame = tk.LabelFrame(main, text=" EXCEL PROCESSOR ", font=('Arial', 11, 'bold'),
                                   bg='#f0f2f5', fg='#2c3e50', padx=10, pady=8)
        file_frame.pack(fill='x', pady=(0, 8))

        f_row = tk.Frame(file_frame, bg='#f0f2f5')
        f_row.pack(fill='x', pady=3)

        tk.Label(f_row, text="Input:", font=('Arial', 10, 'bold'), bg='#f0f2f5').pack(side='left', padx=2)
        tk.Entry(f_row, textvariable=self.input_path, width=28, font=('Arial', 9), bd=2, relief='groove').pack(
            side='left', padx=5)
        tk.Button(f_row, text="Browse", command=self.browse_input,
                  font=('Arial', 9, 'bold'), bg='#4CAF50', fg='white', width=8, cursor='hand2').pack(side='left',
                                                                                                     padx=2)

        tk.Button(f_row, text="Process Excel", command=self.process_data,
                  font=('Arial', 10, 'bold'), bg='#FF9800', fg='white',
                  width=12, height=1, relief='raised', bd=2, cursor='hand2').pack(side='left', padx=10)

        tk.Label(f_row, text="Output:", font=('Arial', 10, 'bold'), bg='#f0f2f5').pack(side='left', padx=2)
        tk.Entry(f_row, textvariable=self.output_path, width=25, font=('Arial', 9), bd=2, relief='groove').pack(
            side='left', padx=5)

        # ===== PLOT =====
        plot_frame = tk.LabelFrame(main, text=" PSa vs Period ", font=('Arial', 12, 'bold'),
                                   bg='#f0f2f5', fg='#2c3e50', padx=10, pady=10)
        plot_frame.pack(fill='both', expand=True, pady=(5, 0))

        self.fig, self.ax = plt.subplots(figsize=(11, 6.5), dpi=100)
        self.fig.patch.set_facecolor('#fafafa')
        self.fig.subplots_adjust(left=0.10, bottom=0.18, right=0.95, top=0.92)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        self.status = tk.Label(main, text="Ready", font=('Arial', 9), fg='#1565C0', bg='#f0f2f5')
        self.status.pack(anchor='w', pady=(5, 0))

        self.plot_initial()

    def browse_input(self):
        fn = filedialog.askopenfilename(filetypes=[("Excel files", "*.xlsx *.xls")])
        if fn:
            self.input_path.set(fn)
            self.output_path.set(f"{os.path.splitext(fn)[0]}_processed.xlsx")
            self.status.config(text=f"Selected: {os.path.basename(fn)}", fg='green')

    def plot_initial(self):
        periods = np.array([0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
                            0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4])
        y_empty = np.ones(len(periods)) * 1e-4
        self.ax.clear()
        self.ax.loglog(periods, y_empty, 'b-', linewidth=0.5, alpha=0.3, label='Ready')

        # PSa and T in bold italic, units normal
        self.ax.set_xlabel('$\it{T}$ (s)', fontsize=18, fontweight='bold')
        self.ax.set_ylabel('$\it{PSa}$ (cm/s²)', fontsize=18, fontweight='bold')

        self.ax.set_xticks([0.03, 0.1, 1, 4])
        self.ax.set_xticklabels(['0.03', '0.1', '1', '4'], fontsize=14)
        self.ax.set_xlim(0.03, 4)
        self.ax.set_ylim(1e-4, 10)
        self.ax.grid(True, which='both', linestyle='--', alpha=0.4, linewidth=0.8)
        self.ax.tick_params(labelsize=14)
        for spine in self.ax.spines.values():
            spine.set_linewidth(1.5)
        self.ax.set_facecolor('#f8f9fa')
        self.ax.legend(loc='best', frameon=False, fontsize=12)

        # Adding credit at bottom right
        self.ax.text(0.998, -0.18, 'Made by Amir Banimahd',
                     transform=self.ax.transAxes, fontsize=10,
                     verticalalignment='center', horizontalalignment='right',
                     color='#888888', style='italic')

        self.canvas.draw()

    def plot_callback(self):
        try:
            mw = self.mw.get()
            rjb = self.rjb.get()
            vs30 = self.vs30.get()
            fm_map = {'Normal': 1, 'Reverse': 2, 'Strike Slip': 3}
            fm = fm_map.get(self.fm_str.get(), 1)
            if not (4 <= mw <= 7.8):
                messagebox.showerror("Error", "Mw must be between 4.0 and 7.8");
                return
            if not (0.1 <= rjb <= 200):
                messagebox.showerror("Error", "RJB must be between 0.1 and 200");
                return
            if not (131 <= vs30 <= 1380):
                messagebox.showerror("Error", "VS30 must be between 131 and 1380");
                return
            oa, ok = call_back_excel(mw, vs30, rjb, fm, self.params_asb14, self.params_kaah15)
            self.pga_asb14.set(oa[0])
            self.pgv_asb14.set(oa[1])
            self.pga_kaah15.set(ok[0])
            self.pgv_kaah15.set(ok[1])

            # Plot data
            plot_data(self.ax, oa, ok)

            # Adding credit at bottom right
            self.ax.text(0.998, -0.18, 'Made by Amir Banimahd',
                         transform=self.ax.transAxes, fontsize=10,
                         verticalalignment='center', horizontalalignment='right',
                         color='#888888', style='italic')

            self.canvas.draw()
            self.status.config(text=f"Plot done | PGA_ASB14={oa[0]:.3f}", fg='green')
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")

    def process_data(self):
        inp = self.input_path.get()
        out = self.output_path.get()
        if not inp or not os.path.exists(inp):
            messagebox.showerror("Error", "Please select a valid input file.")
            return
        if not out:
            messagebox.showerror("Error", "Please specify an output file.")
            return
        self.status.config(text="Processing...", fg='orange')
        try:
            df = pd.read_excel(inp)
            results_asb14, results_kaah15 = [], []
            for i in range(len(df)):
                row = df.iloc[i]
                oa, ok = call_back_excel(float(row[0]), float(row[1]), float(row[2]), int(row[3]),
                                         self.params_asb14, self.params_kaah15)
                results_asb14.append(oa)
                results_kaah15.append(ok)
            param_names = ['PGA', 'PGV', 'PSa_0.030', 'PSa_0.050', 'PSa_0.075', 'PSa_0.100',
                           'PSa_0.150', 'PSa_0.200', 'PSa_0.250', 'PSa_0.300', 'PSa_0.400',
                           'PSa_0.500', 'PSa_0.750', 'PSa_1.000', 'PSa_1.500', 'PSa_2.000',
                           'PSa_2.500', 'PSa_3.000', 'PSa_3.500', 'PSa_4.000']
            input_names = ['Mw', 'VS30', 'RJB', 'FM']
            with pd.ExcelWriter(out) as writer:
                pd.DataFrame(df.iloc[:, :4].values, columns=input_names).join(
                    pd.DataFrame(results_asb14, columns=param_names)).to_excel(
                    writer, sheet_name='Results_ASB14', index=False)
                pd.DataFrame(df.iloc[:, :4].values, columns=input_names).join(
                    pd.DataFrame(results_kaah15, columns=param_names)).to_excel(
                    writer, sheet_name='Results_KAAH15', index=False)
            self.status.config(text=f"Saved: {os.path.basename(out)}", fg='green')
            messagebox.showinfo("Success", f"Results saved to:\n{out}")
        except Exception as e:
            self.status.config(text="Error", fg='red')
            messagebox.showerror("Error", str(e))


def main():
    root = tk.Tk()
    p_asb14, p_kaah15 = load_pinn_models()
    app = PINNApp(root, p_asb14, p_kaah15)
    root.mainloop()


if __name__ == "__main__":
    main()

