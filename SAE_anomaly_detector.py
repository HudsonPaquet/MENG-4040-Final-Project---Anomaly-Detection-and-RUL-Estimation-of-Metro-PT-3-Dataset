#!/usr/bin/env python3

import argparse  
from pathlib import Path 

import matplotlib.dates as mdates 
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd 
from sklearn.preprocessing import StandardScaler 
import torch  
from torch import nn  
from torch.utils.data import DataLoader, TensorDataset 

SAMPLE_SECONDS = 10.0

CONFIGS = {  
    "analog": {                                                                                     # ________Analog sensor model design choices___________
        "hidden": [128, 64, 32],                                                                    # Encoder hidden layer sizes
        "bottleneck": 12,                                                                           # Compressed latent dimension
        "beta": 5.0,                                                                                # KL sparsity penalty weight
        "weight_decay": 1e-5,                                                                       # L2 weight regularization factor
        "rho": 0.05,                                                                                # Target sparsity score for hidden activations
        "batch_size": 64,                                                                           # Training mini-batch size
        "epochs": 80,                                                                               # Number of training passes
        "lpf_alpha": 0.12,                                                                          # Low-pass filter smoothing 
        "normality_threshold": 0.40,                                                                # Cutoff below which cycle is abnormal
    },
    "digital": {                                                                                    # ________Digital sensor model design choices___________
        "hidden": [36, 18],                                                                         
        "bottleneck": 6,                                                                            
        "beta": 6.0,                                                                                
        "weight_decay": 2e-5,                                                                       
        "rho": 0.05,                                                                                
        "batch_size": 64,                                                                           
        "epochs": 80,                                                                               
        "lpf_alpha": 0.10,                                                                          
        "normality_threshold": 0.60,                                                                
    },
}

DEFAULT_DIGITAL_COLUMNS = [                                                                         # Default 7 digital status columns
    "COMP",                                                                                         # Compressor active signal
    "DV_eletric",                                                                                   # Electric discharge valve status
    "Towers",                                                                                       # Air drying tower status
    "MPG",                                                                                          # Pressure/mode signal
    "LPS",                                                                                          # Low-pressure switch status
    "Pressure_switch",                                                                              # Main pressure switch status
    "Caudal_impulses",                                                                              # Flow impulse signal
]

TRUTHY = {"1", "true", "on", "high", "yes", "running", "run"}                                       # Text values treated as 1

## DATA PREP _____________________________________________________________________________START
def to_binary(series: pd.Series) -> pd.Series:                                                      # LATER USED TO CONVERT RUN/IDLE AND DIGITAL COLUMNS TO BINARY 0/1
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) != 0).astype(int) 
    return series.astype(str).str.strip().str.lower().isin(TRUTHY).astype(int)  


def bin_means(values: np.ndarray, n_bins: int) -> list[float]:                                      # Average values across n equal index slices
    if len(values) == 0:                                                                            # Guard against empty slice
        return [0.0] * n_bins 
    
    edges = np.linspace(0, len(values), n_bins + 1, dtype=int)                                      # Compute bin boundary indices
    return [                                                                                        # Build list of per-bin averages
        float(np.nanmean(values[edges[i]:edges[i + 1]])) if edges[i + 1] > edges[i] else 0.0        # 0 if NaN bin
        for i in range(n_bins)  # Iterate over each bin index
    ]
## DATA PREP _____________________________________________________________________________END

## CYCLE SEGMENTATION _____________________________________________________________________________START
def extract_cycles(                                                                                 # SEGEMENT TIME SERIES INTO CYCLES AND COMPUTE FEATURES FOR ANALOG AND DIGITAL MODELS
    df: pd.DataFrame,                                                                              
    timestamp_col: str,                                                                            
    run_col: str,                                                                                   
    tp3_col: str,                                                                                   
    current_col: str,                                                                               
    digital_cols: list[str],                                                                        
):
    work = df.copy()  # Avoid mutating caller DataFrame
    work[timestamp_col] = pd.to_datetime(work[timestamp_col], errors="coerce")                      # Parse timestamps to datetime
    work = work.sort_values(timestamp_col).drop_duplicates(timestamp_col).reset_index(drop=True)    # Order chronologically and deduplicate

    for col in [tp3_col, current_col]:                                                              # FILL MISSING ANALOG VALUES
        work[col] = pd.to_numeric(work[col], errors="coerce").interpolate(limit_direction="both").ffill().bfill()  

    work[run_col] = to_binary(work[run_col])                                                        # CREATE A BINARY COMPRESSOR RUNNING COLUMN
    for col in digital_cols:  
        work[col] = to_binary(work[col])  
    
    run = work[run_col].to_numpy(dtype=int)  # Extract run signal as NumPy array                    
    starts = np.flatnonzero((run == 1) & np.r_[True, run[:-1] == 0])                                #STORE WHEN COMPRESSOR KICKS ON (RISING PULSE)

    analog_names = (  # Feature names for analog model (16 features)                                #CREATE FEATURE NAMES FOR ANALOG MODEL (16 FEATURES)
        [f"TP3_bin_{i}" for i in range(1, 8)]                                                       # 2 run bins + 5 idle bins for TP3
        + [f"MotorCurrent_bin_{i}" for i in range(1, 8)]                                            # 2 run bins + 5 idle bins for current
        + ["T_run_seconds", "T_idle_seconds"]                                                       # Run and idle durations
    )
    digital_names = [f"{col}_ones" for col in digital_cols] + ["T_run_seconds", "T_idle_seconds"]   # 7 counts + 2 durations

    rows = []  
    for i in range(len(starts) - 1):                                                                # Loop over run-start indices to extract cycles
        start, next_start = int(starts[i]), int(starts[i + 1])                                      
        segment = work.iloc[start:next_start]                                                       # Slice from run start to next run start
        if segment.empty:                                                                        
            continue  

        gaps = segment[timestamp_col].diff().dt.total_seconds().dropna()                            # Time steps within segment
        if not gaps.empty and (gaps > 3.0 * SAMPLE_SECONDS).any():                                  # Avoid treating outages as idle time
            continue                                                                                

        local_run = segment[run_col].to_numpy(dtype=int)                                            # Run states inside current segment
        zeros = np.flatnonzero(local_run == 0)                                                      # Indices where compressor turns off
        run_end = int(zeros[0]) if len(zeros) else len(segment)  
        if run_end == 0 or run_end >= len(segment):                                                 # Skip incomplete cycle
            continue  

        run_part = segment.iloc[:run_end]                                                           # Active compressor run portion
        idle_part = segment.iloc[run_end:]                                                          # Idle portion before next run
        run_sec = max(1, int(round(len(run_part) * SAMPLE_SECONDS)))                                # Estimated run duration (seconds)
        idle_sec = max(1, int(round(len(idle_part) * SAMPLE_SECONDS)))                              # Estimated idle duration (seconds)
        cycle_sec = run_sec + idle_sec                                                              # Total cycle duration (seconds)

                                                                                                    #bin means in the cycle for TP3 and current, 
                                                                                                    #2 bins for run, 5 bins for idle
        tp3_bins = bin_means(run_part[tp3_col].to_numpy(float), 2) + bin_means(idle_part[tp3_col].to_numpy(float), 5) 
        cur_bins = bin_means(run_part[current_col].to_numpy(float), 2) + bin_means(idle_part[current_col].to_numpy(float), 5)  
        analog_vals = [v * cycle_sec for v in tp3_bins + cur_bins] + [float(run_sec), float(idle_sec)]  
        digital_vals = [float(segment[c].sum()) for c in digital_cols] + [float(run_sec), float(idle_sec)] 

        row = {  # Metadata and durations for this cycle
            "cycle_start": segment[timestamp_col].iloc[0],  
            "cycle_end": segment[timestamp_col].iloc[-1],  
            "T_run_seconds": run_sec,  
            "T_idle_seconds": idle_sec,  
        }
        row.update(dict(zip(analog_names, analog_vals)))                                            # Add analog features to row
        row.update(dict(zip(digital_names, digital_vals)))                                          # Add digital features to row
        rows.append(row)
        
    print(f"Extracted {len(rows)} cycles from {len(work)} samples")
    print(f"  Analog features: {analog_names}")
    print(f"  Digital features: {digital_names}")
    print("Dataframe example head:\n", pd.DataFrame(rows[9:12]).head(5))
    

    return pd.DataFrame(rows), analog_names, digital_names                                          # Return cycle table and feature name lists
## CYCLE SEGMENTATION _____________________________________________________________________________END

## SPARSE ENCODER, CREATE TRAIN AND DEFINE LOSS FUNCTION _____________________________________________________________________________START

class SparseAutoencoder(nn.Module):                                                                 # SAE NEURAL NETWORK ARCHITECTURE
    def __init__(self, input_dim: int, hidden: list[int], bottleneck: int):                         # Initialize encoder and decoder layers
        super().__init__()    
        enc_sizes = [input_dim, *hidden, bottleneck]                                                # Layer widths from input to bottleneck
        dec_sizes = [bottleneck, *reversed(hidden), input_dim]                                     
        self.encoder = nn.ModuleList(nn.Linear(enc_sizes[i], enc_sizes[i + 1]) for i in range(len(enc_sizes) - 1))  # Build encoder linear layers
        self.decoder = nn.ModuleList(nn.Linear(dec_sizes[i], dec_sizes[i + 1]) for i in range(len(dec_sizes) - 1))  # Build decoder linear layers

    def forward(self, x: torch.Tensor):                                                             # Run forward pass and collect hidden activations
        acts = []                                                                                   # Store sigmoid activations for KL loss
        z = x                                                                                       # Start with input tensor
        for layer in self.encoder:                                                                  # Pass through encoder layers
            z = torch.sigmoid(layer(z))                                                             # Activation [0, 1] using sigmoid
            acts.append(z)  
        for i, layer in enumerate(self.decoder):                                                    # Pass through decoder layers
            z = layer(z)                                                                            # Apply linear projection
            if i < len(self.decoder) - 1:                                                           # Apply sigmoid to hidden decoder layers only
                z = torch.sigmoid(z)                                                                # Keep final output linear for scaled inputs
        return z, acts                                                                              # Return reconstruction and hidden activations


def sparse_loss(recon, target, acts, rho, beta, weight_decay, model):                               # COMPUTE COMBINED LOSS: MSE + L2 + KL SPARSITY
    mse = torch.mean((recon - target) ** 2)                                                         # Mean squared reconstruction error
    l2 = sum(torch.sum(p ** 2) for name, p in model.named_parameters() if "weight" in name)         # Sum squared weights
    eps = 1e-7                                                                                      # Numerical floor/ceiling to avoid log(0)
    kl = torch.zeros((), device=target.device)                                                      # Accumulate KL divergence across layers
    for act in acts:                                                                                # Loop over hidden activation tensors
        rho_hat = torch.clamp(torch.mean(act, dim=0), eps, 1.0 - eps)                               # Average activation per neuron across batch
        kl = kl + torch.sum(                                                                        # Sum KL divergence across neurons in layer
            rho * torch.log(rho / rho_hat) + (1.0 - rho) * torch.log((1.0 - rho) / (1.0 - rho_hat)) # Bernoulli KL formula
        )
    return mse + weight_decay * l2 + beta * kl                                                      # Return combined objective value


def train_sae(x_train: np.ndarray, cfg: dict, device: torch.device, seed: int):                     # SAE TRAINING FUNCTION - Minibatch gradient descent with Adam optimizer
    torch.manual_seed(seed)  
    np.random.seed(seed)  

    model = SparseAutoencoder(x_train.shape[1], cfg["hidden"], cfg["bottleneck"]).to(device)        # Instantiate model on target device
    loader = DataLoader(                                                                            # Wrap training array in batch loader
        TensorDataset(torch.tensor(x_train, dtype=torch.float32)),                                  # Convert training features to float32 tensor
        batch_size=min(cfg["batch_size"], len(x_train)),                                            # Cap batch size at dataset length
        shuffle=True,                                                                               # Shuffle batches each epoch
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)                                       # AdamW optimizer with fixed learning rate

    model.train()                                                                                
    for epoch in range(cfg["epochs"]):                                                              # Loop over training epochs
        total_loss = 0.0                                                                            # Running loss sum for epoch
        batches = 0                                                                                 # Batch counter
        for (batch,) in loader:                                                                     
            batch = batch.to(device)                                                                # Move batch to CPU/GPU
            optimizer.zero_grad()                                                                   # Clear previous gradients
            recon, acts = model(batch)                                                              # Forward pass
            loss = sparse_loss(recon, batch, acts, cfg["rho"], cfg["beta"], cfg["weight_decay"], model)  # Use Sparse Loss function declared earlier
            loss.backward()                                                                         # Backpropagation to optimize gradients
            optimizer.step()                                                                        # Update model weights
            total_loss += float(loss.detach().cpu())                                                
            batches += 1                                                                           

        if (epoch + 1) % 10 == 0 or epoch == 0:                                                     # Log first epoch and every 10th epoch
            print(f"    Epoch {epoch + 1:3d}/{cfg['epochs']} - loss: {total_loss / max(1, batches):.6f}")  # Print average epoch loss

    return model  
## SPARSE ENCODER, CREATE TRAINING LOOP, DEFINE LOSS FUNCTION _____________________________________________________________________________END

## RECONSTRUCTION INPUT FEATURES _____________________________________________________________________________START

def reconstruction_mse(model: SparseAutoencoder, x: np.ndarray, device: torch.device) -> np.ndarray:    # RECONSTRUCT INPUTS AND RETURN PER-CYCLE MSE
    model.eval()                                                                                        # Disable training behavior
    with torch.no_grad():                                                                              
        tensor = torch.tensor(x, dtype=torch.float32, device=device)                                    
        recon, _ = model(tensor)                                                                        # Reconstruct inputs
        return torch.mean((tensor - recon) ** 2, dim=1).cpu().numpy()                                   # Average squared error across features per row
                                                                                       
## RECONSTRUCTION INPUT FEATURES _____________________________________________________________________________END

## PLOTTING _____________________________________________________________________________START
def plot_results(                                                                                       # CREATE AND SAVE DIAGNOSTIC PLOT FOR TEST CYCLES
    model: SparseAutoencoder,                                                                           # Trained SAE model
    test_x: np.ndarray,                                                                                 # Scaled test feature matrix
    test_times: pd.Series,                                                                              # Timestamps corresponding to test cycles
    feature_names: list[str],                                                                           # Feature labels for top plot x-axis
    test_errors: np.ndarray,                                                                            # Reconstruction MSE for each test cycle
    threshold: float,                                                                                   # Anomaly error threshold from training set
    alarm: np.ndarray,                                                                                  # Boolean alarm flags for test cycles
    mode: str,                                                                                          # "analog" or "digital"
    out_dir: Path,                                                                                      # Directory where PNG is saved
    device: torch.device,                                                                               # Execution device
    show: bool,                                                                                         # Whether to display interactive window
):
    out_dir.mkdir(parents=True, exist_ok=True) 
    idx = int(np.argmax(test_errors)) 
    model.eval()  
    with torch.no_grad():  
        sample = torch.tensor(test_x[idx:idx + 1], dtype=torch.float32, device=device)  
        recon = model(sample)[0].cpu().numpy()[0]  

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5)) 
    fig.suptitle(f"{mode.capitalize()} SAE Anomaly Detection") 

    x_pos = np.arange(len(feature_names))  
    ax1.plot(x_pos, test_x[idx], marker="o", label="Original")  
    ax1.plot(x_pos, recon, marker="x", label="Reconstructed") 
    ax1.set_xticks(x_pos)  
    ax1.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)  
    ax1.set_title(f"Highest-Error Cycle ({test_times.iloc[idx]})")  
    ax1.legend()  

    ax2.plot(test_times, test_errors, label="Reconstruction MSE")  
    ax2.axhline(threshold, color="r", linestyle="--", label="Threshold") 
    if np.any(alarm): 
        ax2.scatter(test_times.iloc[alarm], test_errors[alarm], color="r", marker="x", label="Alarm")  
    ax2.set_xlabel("Timestamp")  
    ax2.set_ylabel("MSE")  
    ax2.set_title("Reconstruction Error Over Time")  
    ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax2.xaxis.get_major_locator())) 
    ax2.legend()  

    fig.tight_layout()  
    path = out_dir / f"SAE_{mode}_plot.png"  
    fig.savefig(path, dpi=150)  
    if show:  
        plt.show()  
    plt.close(fig)  
## PLOTTING _____________________________________________________________________________END

def run_detector(                                                                                       # RUN FULL PIPELINE: TRAIN SAE, COMPUTE ERRORS, SMOOTH, FLAG ALARMS, PLOT FOR 
                                                                                                        # ONE MODE (ANALOG OR DIGITAL)
    features: pd.DataFrame,  
    cols: list[str],
    mode: str,  
    train_fraction: float,
    alarm_consecutive: int,  
    device: torch.device, 
    seed: int, 
    plot_dir: Path,  
    show_plots: bool,  
) -> pd.DataFrame:
    cfg = CONFIGS[mode]                                                                                 # Load mode-specific config
    x_all = features[cols].to_numpy(dtype=np.float32)                                                   # Extract feature matrix across all cycles
    split = max(1, min(int(len(x_all) * train_fraction), len(x_all) - 1))                               # Chronological train/test split index

    scaler = StandardScaler() 
    x_train = scaler.fit_transform(x_all[:split]).astype(np.float32)                                    
    x_scaled = scaler.transform(x_all).astype(np.float32)                                               # Transform all cycles with training scaler

    model = train_sae(x_train, cfg, device, seed)                                                       # Train SAE on normal training window
    train_err = reconstruction_mse(model, x_train, device)                                              # Training reconstruction errors
    q1, q3 = np.quantile(train_err, [0.25, 0.75])                                                       # First (Q1, 25%) and third quartiles (Q3, 75%) of training error
    threshold = float(q3 + 3.0 * (q3 - q1))                                                             # Tukey-style upper fence (Q3 + 3*IQR)

    all_err = reconstruction_mse(model, x_scaled, device)                                               # Reconstruction errors for all cycles
    raw_norm = (all_err < threshold).astype(float)                                                      # 1.0 if below threshold (normal), else 0.0
    abnormal = raw_norm < cfg["normality_threshold"]                                                    # Flag cycles where smoothed normality drops too low (ALARM CONDITION)
    alarm = np.zeros(len(abnormal), dtype=bool)                                                         # Initialize alarm array
    streak = 0                                                                                          # Consecutive abnormal cycle counter
    for i, abn in enumerate(abnormal):                                                                  # Scan cycles chronologically
        streak = streak + 1 if abn else 0  
        if streak >= alarm_consecutive:                                                                 # Check if sustained abnormal threshold (consecutive cycles with alarm condition)
            alarm[i] = True                                                                             # Trigger maintenance alarm on this cycle

    test_times = pd.to_datetime(features["cycle_end"].iloc[split:]).reset_index(drop=True)              # Test cycle end timestamps
    plot_results(                                                                                       # Utilize plotting function defined earlier to generate diagnostic figure
        model=model, 
        test_x=x_scaled[split:], 
        test_times=test_times,  
        feature_names=cols,  
        test_errors=all_err[split:],  
        threshold=threshold,  
        alarm=alarm[split:],  
        mode=mode,  
        out_dir=plot_dir,  
        device=device, 
        show=show_plots, 
    )

    return pd.DataFrame({                                                                               # RETURN DETECTION RESULTS AS DATAFRAME
        f"{mode}_reconstruction_mse": all_err,                                                          # Raw cycle MSE
        f"{mode}_error_threshold": threshold,                                                           # Scalar threshold repeated per row
        f"{mode}_normality_raw": raw_norm,                                                              # Unfiltered binary normality
        #f"{mode}_normality_lpf": lpf_norm,                                                              # Smoothed normality score
        f"{mode}_abnormal": abnormal,                                                                   # Abnormal cycle flag
        f"{mode}_maintenance_alarm": alarm,                                                             # Sustained alarm flag
        f"{mode}_training_cycle": np.arange(len(x_all)) < split,                                        # True for training cycles, False for test
    })


def main():                                                                                             # MAIN FUNCTION TO RUN WHEN SCRIPT IS EXECUTED FROM COMMAND LINE
    parser = argparse.ArgumentParser()

    parser.add_argument("csv", help="Input CSV file")

    parser.add_argument(
        "--mode",
        choices=["analog", "digital", "both"],
        default="both"
    )

    parser.add_argument(
        "--digital-columns",
        default=",".join(DEFAULT_DIGITAL_COLUMNS),
        help="Comma-separated digital sensor column names"
    )

    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--alarm-consecutive", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-dir", default="sae_plots")
    parser.add_argument("--output", default="SAE_results.csv")
    parser.add_argument("--show-plots", action="store_true")

    args = parser.parse_args()

    digital_cols = [c.strip() for c in args.digital_columns.split(",") if c.strip()]                    # PIPELINE FLOW STEP 1: Split and clean digital column names
    df = pd.read_csv(args.csv)  

    features, analog_names, digital_names = extract_cycles(                                             # PIPELINE FLOW STEP 2: Extract cycle features from raw time series
        df=df,  
        timestamp_col="timestamp",  
        run_col="COMP", 
        tp3_col="TP3",  
        current_col="Motor_current",  
        digital_cols=digital_cols, 
    )

    device = torch.device("cpu" if not torch.cuda.is_available() else "cuda")  
    output = features.copy()  
    modes = ["analog", "digital"] if args.mode == "both" else [args.mode]  

    for mode in modes:                                                                                  # PIPELINE FLOW STEP 3 & 4: Train and Run detector for each requested mode
        cols = analog_names if mode == "analog" else digital_names  
        pred = run_detector(  
            features, cols, mode, args.train_fraction,  
            args.alarm_consecutive, device, args.seed, 
            Path(args.plot_dir), args.show_plots,  
        )
        output = pd.concat([output, pred], axis=1)  

    output.to_csv(args.output, index=False)                                                             # PIPELINE FLOW STEP 5: Write final results CSV without row index


if __name__ == "__main__":  
    main()  
