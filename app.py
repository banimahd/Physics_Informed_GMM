import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import scipy.io
import warnings
warnings.filterwarnings('ignore')


st.set_page_config(page_title="PINN-GMM: Ground Motion Predictor", layout="wide")


# Custom CSS with effects
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    .main-title {
        font-size: 3.2rem !important;
        font-weight: 800 !important;
        text-align: center !important;
        padding-bottom: 0rem !important;
        margin-bottom: 0rem !important;
        letter-spacing: -1px !important;
        font-family: 'Inter', sans-serif !important;
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-shadow: 0 0 30px rgba(48, 43, 99, 0.2);
    }
    .sub-title {
        text-align: center !important;
        font-size: 1.15rem !important;
        color: #4a4a6a !important;
        margin-top: -0.3rem !important;
        margin-bottom: 1.2rem !important;
        font-weight: 500 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.3px !important;
    }
    .title-divider {
        width: 80px;
        height: 3px;
        background: linear-gradient(90deg, #302b63, #4a4a8a);
        margin: 0.2rem auto 0.5rem auto;
        border-radius: 2px;
    }
    .section-header {
        font-size: 1.3rem !important;
        font-weight: 600 !important;
        color: #16213e !important;
        margin-top: 0.5rem !important;
        margin-bottom: 0.5rem !important;
    }
    .stSidebar .stMarkdown h1 {
        font-size: 1.5rem !important;
    }
    .stSidebar .stMarkdown h2 {
        font-size: 1.2rem !important;
    }
    .stSidebar .stNumberInput label {
        font-size: 1.0rem !important;
        font-weight: 500 !important;
    }
    .stButton button {
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        padding: 0.5rem 2rem !important;
        transition: all 0.2s ease !important;
    }
    .stButton button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 4px 12px rgba(48, 43, 99, 0.3) !important;
    }
    .stDownloadButton button {
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }
    .output-label {
        color: #000000 !important;
    }
    .output-value-blue {
        color: #1565C0 !important;
    }
    .output-value-red {
        color: #C62828 !important;
    }
    .model-name-blue {
        color: #1565C0 !important;
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        margin-bottom: 1.2rem !important;
        display: block !important;
    }
    .model-name-red {
        color: #C62828 !important;
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        margin-top: 1.5rem !important;
        margin-bottom: 1.2rem !important;
        display: block !important;
    }
</style>
""", unsafe_allow_html=True)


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


@st.cache_resource
def load_pinn_models():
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

    pga_asb14 = np.exp(pre_asb14[0]) * 986
    pgv_asb14 = np.exp(pre_asb14[1])
    pga_kaah15 = np.exp(pre_kaah15[0]) * 986
    pgv_kaah15 = np.exp(pre_kaah15[1])

    psas_asb14 = [round(np.exp(pre_asb14[i]) * 986, 5) for i in range(2, 20)]
    psas_kaah15 = [round(np.exp(pre_kaah15[i]) * 986, 5) for i in range(2, 20)]

    output_asb14 = np.array([pga_asb14, pgv_asb14] + psas_asb14)
    output_kaah15 = np.array([pga_kaah15, pgv_kaah15] + psas_kaah15)

    return output_asb14, output_kaah15


def plot_data(ax, outputs_asb14, outputs_kaah15):
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

    periods = np.array([0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
                        0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4])
    y_asb14 = np.array(outputs_asb14[2:20])
    y_kaah15 = np.array(outputs_kaah15[2:20])
    y_asb14 = np.maximum(y_asb14, 1e-10)
    y_kaah15 = np.maximum(y_kaah15, 1e-10)

    ax.clear()
    ax.loglog(periods, y_asb14, 'b-', linewidth=2.5, label='PINN$_{ASB14}$')
    ax.loglog(periods, y_kaah15, 'r-', linewidth=2.5, label='PINN$_{KAAH15}$')

    ax.legend(loc='best', frameon=False, fontsize=18)

    ax.set_xlabel('T (s)', fontsize=24, fontweight='bold')
    ax.set_ylabel('PSa (cm/s²)', fontsize=24, fontweight='bold')

    ax.set_xticks([0.03, 0.1, 1, 4])
    ax.set_xticklabels(['0.03', '0.1', '1', '4'], fontsize=20)

    ax.tick_params(axis='y', labelsize=20)

    all_values = np.concatenate([y_asb14, y_kaah15])
    all_values = all_values[all_values > 1e-10]
    if len(all_values) > 0:
        min_val = np.min(all_values) * 0.8
        max_val = np.max(all_values) * 1.5
        ax.set_ylim(min_val, max_val)
    else:
        ax.set_ylim(1e-4, 10)

    ax.grid(True, which='both', linestyle='--', alpha=0.5, linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.set_facecolor('#f8f9fa')


def process_excel_file(df, params_asb14, params_kaah15):
    results_asb14 = []
    results_kaah15 = []

    data = df.values

    start_row = 0
    for i in range(min(3, len(data))):
        try:
            float(data[i][0])
            start_row = i
            break
        except:
            start_row = i + 1
            continue

    for i in range(start_row, len(data)):
        row = data[i]
        try:
            mw = float(row[0])
            vs30 = float(row[1])
            rjb = float(row[2])
            fm = int(row[3])

            oa, ok = call_back_excel(mw, vs30, rjb, fm, params_asb14, params_kaah15)
            results_asb14.append(oa)
            results_kaah15.append(ok)
        except:
            continue

    return results_asb14, results_kaah15


def main():
    # Title with effects
    st.markdown('<p class="main-title">PINN-GMM</p>', unsafe_allow_html=True)
    st.markdown('<div class="title-divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Physics-Informed Neural Network Ground Motion Model</p>', unsafe_allow_html=True)

    with st.spinner("Loading PINN models..."):
        params_asb14, params_kaah15 = load_pinn_models()

    with st.sidebar:
        st.markdown('<p class="section-header">📥 Inputs</p>', unsafe_allow_html=True)

        mw = st.number_input("Mw", min_value=4.0, max_value=7.8, value=6.5, step=0.1)
        rjb = st.number_input("RJB (km)", min_value=0.1, max_value=200.0, value=30.0, step=0.1)
        vs30 = st.number_input("VS30 (m/s)", min_value=131.0, max_value=1380.0, value=360.0, step=10.0)
        fm = st.selectbox("FM", options=['Normal', 'Reverse', 'Strike Slip'], index=0)

        if st.button("📊 Plot", type="primary", use_container_width=True):
            fm_map = {'Normal': 1, 'Reverse': 2, 'Strike Slip': 3}
            fm_val = fm_map[fm]
            with st.spinner("Calculating..."):
                oa, ok = call_back_excel(mw, vs30, rjb, fm_val, params_asb14, params_kaah15)
                st.session_state['oa'] = oa
                st.session_state['ok'] = ok
                st.session_state['calculated'] = True
                st.session_state['pga_asb14'] = oa[0]
                st.session_state['pgv_asb14'] = oa[1]
                st.session_state['pga_kaah15'] = ok[0]
                st.session_state['pgv_kaah15'] = ok[1]

        st.markdown("---")
        st.markdown('<p style="font-size:0.8rem; color:#888; text-align:center; margin-top:1rem;">Made by Amir Banimahd</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([0.35, 0.65])

    with col1:
        st.markdown('<p class="section-header">📤 Outputs</p>', unsafe_allow_html=True)

        st.markdown(
            '<p class="model-name-blue">PINN<sub>ASB14</sub></p>',
            unsafe_allow_html=True
        )

        pga_asb14 = st.session_state.get('pga_asb14', 0)
        pgv_asb14 = st.session_state.get('pgv_asb14', 0)

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            st.markdown(
                f'<p class="output-label" style="font-size:1.0rem; font-weight:600; margin:0;">PGA (cm/s²) : <span class="output-value-blue" style="font-size:2.0rem; font-weight:700;">{pga_asb14:.2f}</span></p>',
                unsafe_allow_html=True
            )
        with col_a2:
            st.markdown(
                f'<p class="output-label" style="font-size:1.0rem; font-weight:600; margin:0;">PGV (cm/s) : <span class="output-value-blue" style="font-size:2.0rem; font-weight:700;">{pgv_asb14:.2f}</span></p>',
                unsafe_allow_html=True
            )

        st.markdown(
            '<p class="model-name-red">PINN<sub>KAAH15</sub></p>',
            unsafe_allow_html=True
        )

        pga_kaah15 = st.session_state.get('pga_kaah15', 0)
        pgv_kaah15 = st.session_state.get('pgv_kaah15', 0)

        col_k1, col_k2 = st.columns(2)
        with col_k1:
            st.markdown(
                f'<p class="output-label" style="font-size:1.0rem; font-weight:600; margin:0;">PGA (cm/s²) : <span class="output-value-red" style="font-size:2.0rem; font-weight:700;">{pga_kaah15:.2f}</span></p>',
                unsafe_allow_html=True
            )
        with col_k2:
            st.markdown(
                f'<p class="output-label" style="font-size:1.0rem; font-weight:600; margin:0;">PGV (cm/s) : <span class="output-value-red" style="font-size:2.0rem; font-weight:700;">{pgv_kaah15:.2f}</span></p>',
                unsafe_allow_html=True
            )

        st.markdown("---")
        st.markdown('<p class="section-header">📁 Excel Processor</p>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Upload Excel file", type=['xlsx', 'xls'])
        if uploaded_file is not None:
            try:
                df = pd.read_excel(uploaded_file, header=0)
                test_row = df.iloc[0].values
                float(test_row[0])
            except:
                df = pd.read_excel(uploaded_file, header=None)

            st.caption(f"Rows: {len(df)}")
            if st.button("Process Excel", use_container_width=True):
                with st.spinner("Processing..."):
                    results_asb14, results_kaah15 = process_excel_file(df, params_asb14, params_kaah15)

                    if len(results_asb14) == 0:
                        st.error("No valid data rows found.")
                    else:
                        param_names = ['PGA', 'PGV', 'PSa_0.030', 'PSa_0.050', 'PSa_0.075', 'PSa_0.100',
                                       'PSa_0.150', 'PSa_0.200', 'PSa_0.250', 'PSa_0.300', 'PSa_0.400',
                                       'PSa_0.500', 'PSa_0.750', 'PSa_1.000', 'PSa_1.500', 'PSa_2.000',
                                       'PSa_2.500', 'PSa_3.000', 'PSa_3.500', 'PSa_4.000']
                        input_names = ['Mw', 'VS30', 'RJB', 'FM']

                        valid_data = df.iloc[:len(results_asb14), :4].values

                        df_asb14 = pd.DataFrame(np.hstack([valid_data, np.array(results_asb14)]),
                                                columns=input_names + param_names)
                        df_kaah15 = pd.DataFrame(np.hstack([valid_data, np.array(results_kaah15)]),
                                                 columns=input_names + param_names)
                        st.success(f"✅ {len(results_asb14)} rows processed!")

                        from io import BytesIO
                        with BytesIO() as output:
                            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                                df_asb14.to_excel(writer, sheet_name='Results_ASB14', index=False)
                                df_kaah15.to_excel(writer, sheet_name='Results_KAAH15', index=False)
                            st.download_button(
                                label="📥 Download Results",
                                data=output.getvalue(),
                                file_name="results.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                            )

    with col2:
        st.markdown('<p class="section-header">📈 PSa vs Period</p>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        fig.patch.set_facecolor('#fafafa')
        fig.subplots_adjust(left=0.12, bottom=0.15, right=0.95, top=0.92)

        if st.session_state.get('calculated', False):
            plot_data(ax, st.session_state['oa'], st.session_state['ok'])
        else:
            periods = np.array([0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
                                0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4])
            y_empty = np.ones(len(periods)) * 1e-4
            ax.loglog(periods, y_empty, 'b-', linewidth=0.5, alpha=0.3, label='Ready')
            ax.set_xlabel('T (s)', fontsize=24, fontweight='bold')
            ax.set_ylabel('PSa (cm/s²)', fontsize=24, fontweight='bold')
            ax.set_xticks([0.03, 0.1, 1, 4])
            ax.set_xticklabels(['0.03', '0.1', '1', '4'], fontsize=20)
            ax.set_xlim(0.03, 4)
            ax.set_ylim(1e-4, 10)
            ax.grid(True, which='both', linestyle='--', alpha=0.4, linewidth=0.8)
            ax.tick_params(axis='both', labelsize=20)
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)
            ax.set_facecolor('#f5f5f5')
            ax.legend(loc='best', frameon=False, fontsize=18)

        st.pyplot(fig)


if __name__ == "__main__":
    main()
