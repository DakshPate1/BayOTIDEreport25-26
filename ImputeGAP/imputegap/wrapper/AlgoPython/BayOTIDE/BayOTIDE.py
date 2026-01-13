# ===============================================================================================================
# SOURCE: https://github.com/xuangu-fang/BayOTIDE
#
# THIS CODE HAS BEEN MODIFIED TO ALIGN WITH THE REQUIREMENTS OF IMPUTEGAP (https://arxiv.org/abs/2503.15250),
#   WHILE STRIVING TO REMAIN AS FAITHFUL AS POSSIBLE TO THE ORIGINAL IMPLEMENTATION.
#
# FOR ADDITIONAL DETAILS, PLEASE REFER TO THE ORIGINAL PAPER:
# https://arxiv.org/abs/2308.14906
# ===============================================================================================================


import os
import numpy as np
import torch 
import sys
import imputegap
from imputegap.recovery.manager import TimeSeries
from imputegap.tools import utils
sys.path.append("../")
import tqdm
import yaml
torch.random.manual_seed(300)
from imputegap.wrapper.AlgoPython.BayOTIDE import utils_BayOTIDE, model_BayOTIDE
import warnings
warnings.filterwarnings("ignore")
torch.random.manual_seed(300)


def generate_mask(data_matrix, drop_rate=0.8, valid_rate=0.2, verbose=False):
    """
    Generate train/test/valid masks based only on existing NaN positions in data_matrix.
    """
    nan_mask = np.isnan(data_matrix)
    nan_indices = np.argwhere(nan_mask)
    np.random.shuffle(nan_indices)

    n = len(nan_indices)
    n_test = int(n * drop_rate)
    n_valid = int(n * valid_rate)
    n_train = n - n_test - n_valid

    if verbose:
        print(f"\n{n =}")

    # Sanity check
    if verbose:
        print(f"\n{n_test =}")
        print(f"{n_valid =}")
        print(f"{n_train =}\n")

    train_idx = nan_indices[:n_train]
    test_idx = nan_indices[n_train:n_train + n_test]
    valid_idx = nan_indices[n_train + n_test:]

    if verbose:
        print(f"\n{train_idx.shape =}")
        print(f"{test_idx.shape =}")
        print(f"{valid_idx.shape =}\n")

    mask_train = np.zeros_like(data_matrix, dtype=np.uint8)
    mask_test = np.zeros_like(data_matrix, dtype=np.uint8)
    mask_valid = np.zeros_like(data_matrix, dtype=np.uint8)

    mask_train[tuple(train_idx.T)] = 1
    mask_test[tuple(test_idx.T)] = 1
    mask_valid[tuple(valid_idx.T)] = 1

    # Sanity check
    if verbose:
        print(f"\nTrain mask NaNs: {mask_train.sum()}")
        print(f"Test mask NaNs: {mask_test.sum()}")
        print(f"Valid mask NaNs: {mask_valid.sum()}")

        print(f"{mask_train.shape =}")
        print(f"{mask_test.shape =}")
        print(f"{mask_valid.shape =}\n")

    return mask_train, mask_test, mask_valid


def recovBayOTIDE(incomp_m, K_trend=None, K_season=None, n_season=None, K_bias=None, time_scale=None, a0=None, b0=None, v=None, num_workers=0, tr_ratio=0.9, kernel_season_freq_list=None, kernel_season_lengthscale_list=None, config=None, args=None, verbose=True, mask_train=None, mask_test=None, mask_valid=None):
    """
    Run BayOTIDE model using a provided NumPy data matrix instead of loading from a file.

    :param data_matrix: Preloaded NumPy matrix containing time series data (N x T).
    :param K_trend: Number of trend factors (optional, overrides config if provided).
    :param K_season: Number of seasonal factors (optional, overrides config if provided).
    :param n_season: Number of seasonal components per factor (optional, overrides config if provided).
    :param K_bias: Number of bias factors (optional, overrides config if provided).
    :param time_scale: Scaling factor for the time step (optional, overrides config if provided).
    :param a0: Prior hyperparameter for variance scaling (optional, overrides config if provided).
    :param b0: Prior hyperparameter for variance scaling (optional, overrides config if provided).
    :param v: Variance hyperparameter for noise modeling (optional, overrides config if provided).
    :param tr_ratio: ratio of the training set.
    :param config: Dictionary containing hyperparameters (optional).
    :param args: Parsed arguments for the model (optional).
    :param mask_train: Optional pre-defined training mask (N x T). If provided, skips mask generation.
    :param mask_test: Optional pre-defined test mask (N x T). If provided, skips mask generation.
    :param mask_valid: Optional pre-defined validation mask (N x T). If provided, skips mask generation.
    :return: Imputed time series matrix (N x T).
    """

    final_result = incomp_m.copy()
    mask_original_nan = np.isnan(incomp_m)

    nan_replacement             = -99999
    artificial_training_drop    = 0.4
    ts_ratio                    = 0.9
    val_ratio                   = 1-ts_ratio
    offset                      = 0.05

    if verbose:
        print(f"(IMPUTATION) BayOTIDE\n\tMatrix: {incomp_m.shape[0]}, {incomp_m.shape[1]}\n\tK_trend: {K_trend}\n\tK_season: {K_season}\n\tn_season: {n_season}\n\tK_bias: {K_bias}\n\ttime_scale: {time_scale}\n\ta0: {a0}\n\tb0: {b0}\n\tnum_workers: {num_workers}\n\ttr_ratio: {tr_ratio}\n")

    # Check if masks are provided - if so, skip mask generation
    use_provided_masks = (mask_train is not None and mask_test is not None and mask_valid is not None)
    
    # Determine which positions need imputation
    # When masks are provided, incomp_m is raw_data (no NaNs), so we use the masks
    # When masks are not provided, incomp_m has NaNs, so we use mask_original_nan
    # Also save original raw_data for correct evaluation when masks are provided
    raw_data_for_save = None  # Will be set if masks are provided
    if use_provided_masks:
        # IMPORTANT: Keep a copy of the original raw_data BEFORE applying prevent_leakage
        # This will be saved as 'raw_data' in the .npy file for correct evaluation
        raw_data_for_save = incomp_m.copy()  # Original ground truth without any modifications
        
        # Combine test and valid masks to get all positions that need imputation
        if mask_test.dtype != bool:
            mask_test_bool = (mask_test == 1)
        else:
            mask_test_bool = mask_test
        if mask_valid.dtype != bool:
            mask_valid_bool = (mask_valid == 1)
        else:
            mask_valid_bool = mask_valid
        mask_to_impute = mask_test_bool | mask_valid_bool
    else:
        mask_to_impute = mask_original_nan
    
    if use_provided_masks:
        if verbose:
            print(f"  ✓ Using provided masks (skipping mask generation)")
            print(f"    mask_train: {mask_train.sum()} positions")
            print(f"    mask_test: {mask_test.sum()} positions")
            print(f"    mask_valid: {mask_valid.sum()} positions")
        
        # Use provided masks directly
        # When masks are provided, incomp_m should be the ground truth (raw_data)
        # We need to create the incomplete version by setting test+valid to NaN
        # Convert masks to boolean if needed
        if mask_test.dtype != bool:
            mask_test_bool = (mask_test == 1)
        else:
            mask_test_bool = mask_test
        if mask_valid.dtype != bool:
            mask_valid_bool = (mask_valid == 1)
        else:
            mask_valid_bool = mask_valid
            
        combined_test_valid_mask = mask_test_bool | mask_valid_bool
        
        # gt_data_matrix is the ground truth (raw_data) - use incomp_m as ground truth
        # raw_data_for_save was already set above in the first if use_provided_masks block
        gt_data_matrix = incomp_m.copy()
        # cont_data_matrix is the incomplete version with test+valid as NaN
        cont_data_matrix = incomp_m.copy()
        cont_data_matrix[combined_test_valid_mask] = np.nan
        
        # Apply prevent_leakage: replace test+valid positions with nan_replacement to prevent data leakage
        # This is what the model expects for training (it sees -99999 at test/valid positions)
        gt_data_matrix = utils.prevent_leakage(gt_data_matrix, combined_test_valid_mask.astype(np.uint8), nan_replacement, False)
    else:
        # building test set ================================================================================================
        gt_data_matrix = incomp_m.copy()
        cont_data_matrix = incomp_m.copy()

        original_missing_ratio = utils.get_missing_ratio(cont_data_matrix)
        
        # Adjust tr_ratio if original_missing_ratio is too high for the default tr_ratio
        # The condition for prepare_testing_set to return error is: original_missing_ratio > 1 - tr_ratio
        # So we need: tr_ratio <= 1 - original_missing_ratio
        observed_ratio = 1.0 - original_missing_ratio
        
        # If observed_ratio < tr_ratio, we need to adjust tr_ratio to match observed_ratio
        adjusted_tr_ratio = tr_ratio
        if observed_ratio < tr_ratio:
            # Adjust tr_ratio to be slightly less than observed_ratio to ensure prepare_testing_set passes
            adjusted_tr_ratio = max(0.5, observed_ratio - 0.01)  # Small buffer, minimum 0.5
            if verbose:
                print(f"  ⚠ Adjusting tr_ratio from {tr_ratio:.3f} to {adjusted_tr_ratio:.3f} "
                      f"to accommodate {original_missing_ratio:.1%} original missing data")
        
        cont_data_matrix, new_mask, error = utils.prepare_testing_set(incomp_m=cont_data_matrix, original_missing_ratio=original_missing_ratio, tr_ratio=adjusted_tr_ratio, verbose=False)
        
        if error:
            return incomp_m
        gt_data_matrix = utils.prevent_leakage(gt_data_matrix, new_mask, nan_replacement, False)
        # building test set ================================================================================================

    sub_tensor = torch.from_numpy(gt_data_matrix).float()
    zero_ratio = (sub_tensor == nan_replacement).sum().item() / sub_tensor.numel()

    if config is None:
        # Get directory of current file
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, "config_bayotide.yaml")

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        if verbose:
            print(f"\nloading of the configuration file : {config_path}")

    # Conditional updates
    if K_trend is not None:
        config["K_trend"] = K_trend
    if K_season is not None:
        config["K_season"] = K_season
    if n_season is not None:
        config["n_season"] = n_season
    if K_bias is not None:
        config["K_bias"] = K_bias
    if time_scale is not None:
        config["time_scale"] = time_scale
    if a0 is not None:
        config["a0"] = a0
    if b0 is not None:
        config["b0"] = b0
    if v is not None:
        config["v"] = v
    if kernel_season_freq_list is not None:
        config["kernel"]["kernel_season"]["freq_list"] = kernel_season_freq_list
    if kernel_season_lengthscale_list is not None:
        config["kernel"]["kernel_season"]["lengthscale_list"] = kernel_season_lengthscale_list

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if verbose:
        print(f"Using device: {device}\n")

    # Set device in config
    config["device"] = device
    seed = config["seed"]

    data_save = {}
    data_save['ndims'] = sub_tensor.shape
    # When masks are provided, use the original raw_data (before prevent_leakage) for correct evaluation
    # Otherwise, use sub_tensor (which is gt_data_matrix after prevent_leakage)
    if use_provided_masks and raw_data_for_save is not None:
        data_save['raw_data'] = torch.from_numpy(raw_data_for_save).float()
    else:
        data_save['raw_data'] = sub_tensor
    data_save['data'] = []
    data_save['time_uni'] = np.linspace(0, 1, sub_tensor.shape[1])

    for i in range(config["num_fold"]):
        # building masks================================================================================================
        if use_provided_masks:
            # Use provided masks directly (convert to uint8 if needed)
            if mask_train.dtype != np.uint8:
                mask_train_uint8 = mask_train.astype(np.uint8)
            else:
                mask_train_uint8 = mask_train
            if mask_test.dtype != np.uint8:
                mask_test_uint8 = mask_test.astype(np.uint8)
            else:
                mask_test_uint8 = mask_test
            if mask_valid.dtype != np.uint8:
                mask_valid_uint8 = mask_valid.astype(np.uint8)
            else:
                mask_valid_uint8 = mask_valid
            if verbose:
                print(f"  ✓ Using provided masks for fold {i}")
        else:
            # Generate masks using the standard procedure
            mask_test, mask_valid, nbr_nans = utils.split_mask_bwt_test_valid(cont_data_matrix, test_rate=ts_ratio, valid_rate=val_ratio, verbose=False, seed=seed)
            mask_train = utils.generate_random_mask(gt=gt_data_matrix, mask_test=mask_test, mask_valid=mask_valid, droprate=artificial_training_drop, offset=offset, verbose=False, seed=seed)
            mask_train_uint8 = mask_train.astype(np.uint8) if mask_train.dtype != np.uint8 else mask_train
            mask_test_uint8 = mask_test.astype(np.uint8) if mask_test.dtype != np.uint8 else mask_test
            mask_valid_uint8 = mask_valid.astype(np.uint8) if mask_valid.dtype != np.uint8 else mask_valid
        # building masks================================================================================================

        data_save['data'].append({'mask_train': mask_train_uint8, 'mask_test': mask_test_uint8, 'mask_valid': mask_valid_uint8})


    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, config["data_path"])
    np.save(file_path, data_save)
    config["data_path"] = file_path

    if verbose:
        print(f"Data saved to {file_path}")

    data_file = file_path
    hyper_dict = config

    INNER_ITER = hyper_dict["INNER_ITER"]
    EVALU_T = hyper_dict["EVALU_T"]

    if verbose:
        print("\n\ntraining...")

    for fold_id in range(config["num_fold"]):

        data_dict = utils_BayOTIDE.make_data_dict(hyper_dict, data_file, fold=fold_id)

        model = model_BayOTIDE.BayTIDE(hyper_dict, data_dict)

        model.reset()

        # one-pass along the time axis
        for T_id in tqdm.tqdm(range(model.T)):
            model.filter_predict(T_id)
            model.msg_llk_init()

            if model.mask_train[:, T_id].sum() > 0:  # at least one obseved data at current step
                for inner_it in range(INNER_ITER):
                    flag = (inner_it == (INNER_ITER - 1))

                    model.msg_approx_U(T_id)
                    model.filter_update(T_id, flag)

                    model.msg_approx_W(T_id)
                    model.post_update_W(T_id)

                model.msg_approx_tau(T_id)
                model.post_update_tau(T_id)

            else:
                model.filter_update_fake(T_id)

            if T_id % EVALU_T == 0 or T_id == model.T - 1:
                _, loss_dict = model.model_test(T_id)

                if verbose:
                    print("T_id = {}, train_rmse = {:.3f}, test_rmse= {:.3f}".format(T_id, loss_dict["train_RMSE"], loss_dict["test_RMSE"]))

    if verbose:
        print('\nsmoothing back...')

    model.smooth()
    model.post_update_U_after_smooth(0)

    # Run model test and get predictions
    pred, loss_dict = model.model_test(T_id)

    if verbose:
        print(f"\t{pred.shape =}")

    # Fill positions that need imputation with predictions
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()

    # Use mask_to_impute which is either mask_original_nan (when masks not provided) 
    # or combined test+valid mask (when masks are provided)
    if verbose and use_provided_masks:
        print(f"\tFilling {mask_to_impute.sum()} positions with predictions")
        print(f"\tPrediction stats: min={pred.min():.4f}, max={pred.max():.4f}, mean={pred.mean():.4f}")
        print(f"\tOriginal values at positions to fill: min={final_result[mask_to_impute].min():.4f}, max={final_result[mask_to_impute].max():.4f}, mean={final_result[mask_to_impute].mean():.4f}")
    
    final_result[mask_to_impute] = pred[mask_to_impute]
    
    if verbose and use_provided_masks:
        print(f"\tAfter filling: min={final_result[mask_to_impute].min():.4f}, max={final_result[mask_to_impute].max():.4f}, mean={final_result[mask_to_impute].mean():.4f}")

    if verbose:
        print(f"\t{final_result.shape =}")

    return final_result


class BayOTIDEStreaming:
    """
    Streaming wrapper for BayOTIDE model that implements StreamingImputer interface.
    
    This class adapts the BayOTIDE model for real-time streaming evaluation,
    processing data one timestamp at a time while maintaining internal state.
    
    Example
    -------
        >>> from imputegap.wrapper.AlgoPython.BayOTIDE.BayOTIDE import BayOTIDEStreaming
        >>> import numpy as np
        >>> 
        >>> # Create incomplete data
        >>> data = np.random.randn(10, 100)
        >>> data[data < -1] = np.nan  # Introduce missing values
        >>> 
        >>> # Initialize streaming model
        >>> model = BayOTIDEStreaming(data, K_trend=10, K_season=2)
        >>> 
        >>> # Process timestamps
        >>> for t in range(100):
        >>>     observed = data[:, t]
        >>>     missing_mask = np.isnan(observed)
        >>>     model.process_timestamp(observed, t, missing_mask)
        >>>     imputations = model.get_current_imputations()
    """
    """
    Streaming wrapper for BayOTIDE model that implements StreamingImputer interface.
    
    This class adapts the BayOTIDE model for real-time streaming evaluation,
    processing data one timestamp at a time while maintaining internal state.
    
    Parameters
    ----------
    incomp_data : np.ndarray
        Initial incomplete data matrix (shape: N x T). Missing values should be NaN.
    K_trend : int, optional
        Number of trend factors (default: 20).
    K_season : int, optional
        Number of seasonal factors (default: 2).
    n_season : int, optional
        Number of seasonal components per factor (default: 5).
    K_bias : int, optional
        Number of bias factors (default: 1).
    time_scale : float, optional
        Time scaling factor (default: 1.0).
    a0 : float, optional
        Hyperparameter for prior distribution (default: 0.6).
    b0 : float, optional
        Hyperparameter for prior distribution (default: 2.5).
    v : float, optional
        Variance parameter (default: 0.5).
    tr_ratio : float, optional
        Training ratio (default: 0.9).
    kernel_season_freq_list : list, optional
        List of seasonal frequencies.
    kernel_season_lengthscale_list : list, optional
        List of seasonal lengthscales.
    verbose : bool, optional
        Whether to print progress messages (default: False).
    """
    
    def __init__(self, incomp_data, K_trend=20, K_season=2, n_season=5, K_bias=1,
                 time_scale=1.0, a0=0.6, b0=2.5, v=0.5, tr_ratio=0.9,
                 kernel_season_freq_list=None, kernel_season_lengthscale_list=None,
                 verbose=False):
        from imputegap.recovery.streaming import StreamingImputer
        
        self.incomp_data = incomp_data
        self.N, self.T = incomp_data.shape
        self.verbose = verbose
        
        # Store parameters
        self.K_trend = K_trend
        self.K_season = K_season
        self.n_season = n_season
        self.K_bias = K_bias
        self.time_scale = time_scale
        self.a0 = a0
        self.b0 = b0
        self.v = v
        self.tr_ratio = tr_ratio
        self.kernel_season_freq_list = kernel_season_freq_list
        self.kernel_season_lengthscale_list = kernel_season_lengthscale_list
        
        # Initialize model (will be created in reset)
        self.model = None
        self.current_timestamp = 0
        self.INNER_ITER = 3
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the BayTIDE model with current data."""
        import numpy as np
        import torch
        
        # Prepare data
        nan_replacement = -99999
        gt_data_matrix = self.incomp_data.copy()
        cont_data_matrix = self.incomp_data.copy()
        
        original_missing_ratio = utils.get_missing_ratio(cont_data_matrix)
        cont_data_matrix, new_mask, error = utils.prepare_testing_set(
            incomp_m=cont_data_matrix, 
            original_missing_ratio=original_missing_ratio, 
            tr_ratio=self.tr_ratio, 
            verbose=False
        )
        
        if error:
            raise ValueError("Failed to prepare testing set")
        
        gt_data_matrix = utils.prevent_leakage(gt_data_matrix, new_mask, nan_replacement, False)
        
        # Generate masks
        mask_train, mask_test, mask_valid = generate_mask(cont_data_matrix, 
                                                          drop_rate=0.8, 
                                                          valid_rate=0.2, 
                                                          verbose=False)
        
        # Load config
        import torch
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, "config_bayotide.yaml")
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            # Default config with all required keys
            device = "cuda" if torch.cuda.is_available() else "cpu"
            config = {
                "K_trend": self.K_trend,
                "K_season": self.K_season,
                "n_season": self.n_season,
                "K_bias": self.K_bias,
                "time_scale": self.time_scale,
                "a0": self.a0,
                "b0": self.b0,
                "v": self.v,
                "DAMPING_U": 0.5,
                "DAMPING_W": 0.5,
                "DAMPING_tau": 0.5,
                "device": device,
                "fix_int": True,
                "seed": 300,
                "num_fold": 1,
                "INNER_ITER": 3,
                "EVALU_T": 10,
                "kernel": {
                    "kernel_trend": {
                        "type": "Matern_23",
                        "lengthscale": 2.0,
                        "variance": 1.0,
                        "noise": 0.1
                    },
                    "kernel_season": {
                        "freq_list": [1.0, 2.0] if self.K_season >= 2 else [1.0],
                        "lengthscale_list": [1.0, 1.0] if self.K_season >= 2 else [1.0],
                        "noise": 0.1
                    }
                }
            }
        
        # Ensure device is set (config file may not have it)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        config["device"] = device
        
        # Ensure required keys exist
        if "fix_int" not in config:
            config["fix_int"] = True
        if "seed" not in config:
            config["seed"] = 300
        if "num_fold" not in config:
            config["num_fold"] = 1
        if "INNER_ITER" not in config:
            config["INNER_ITER"] = 3
        if "EVALU_T" not in config:
            config["EVALU_T"] = 10
        
        # Override with provided parameters
        if self.K_trend is not None:
            config["K_trend"] = self.K_trend
        if self.K_season is not None:
            config["K_season"] = self.K_season
        if self.n_season is not None:
            config["n_season"] = self.n_season
        if self.K_bias is not None:
            config["K_bias"] = self.K_bias
        if self.time_scale is not None:
            config["time_scale"] = self.time_scale
        if self.a0 is not None:
            config["a0"] = self.a0
        if self.b0 is not None:
            config["b0"] = self.b0
        if self.v is not None:
            config["v"] = self.v
        if self.kernel_season_freq_list is not None:
            if "kernel" not in config:
                config["kernel"] = {}
            if "kernel_season" not in config["kernel"]:
                config["kernel"]["kernel_season"] = {}
            config["kernel"]["kernel_season"]["freq_list"] = self.kernel_season_freq_list
        if self.kernel_season_lengthscale_list is not None:
            if "kernel" not in config:
                config["kernel"] = {}
            if "kernel_season" not in config["kernel"]:
                config["kernel"]["kernel_season"] = {}
            config["kernel"]["kernel_season"]["lengthscale_list"] = self.kernel_season_lengthscale_list
        
        # Create data dict manually (similar to recovBayOTIDE)
        # Ensure data is in correct format: (N, T) where N=series, T=timestamps
        # cont_data_matrix should be (N, T) from numpy array
        data_N, data_T = cont_data_matrix.shape[0], cont_data_matrix.shape[1]
        
        # Verify shape matches expectations
        if data_N != self.N or data_T != self.T:
            if self.verbose:
                print(f"Warning: Data shape ({data_N}, {data_T}) doesn't match expected ({self.N}, {self.T})")
            # Update to match actual data shape
            self.N, self.T = data_N, data_T
        
        # Build data structure similar to what make_data_dict expects
        time_uni = np.linspace(0, 1, data_T) * config["time_scale"]
        
        # Ensure masks match data shape
        if isinstance(mask_train, np.ndarray):
            if mask_train.shape != (data_N, data_T):
                raise ValueError(f"mask_train shape {mask_train.shape} doesn't match data shape ({data_N}, {data_T})")
        if isinstance(mask_test, np.ndarray):
            if mask_test.shape != (data_N, data_T):
                raise ValueError(f"mask_test shape {mask_test.shape} doesn't match data shape ({data_N}, {data_T})")
        if isinstance(mask_valid, np.ndarray):
            if mask_valid.shape != (data_N, data_T):
                raise ValueError(f"mask_valid shape {mask_valid.shape} doesn't match data shape ({data_N}, {data_T})")
        
        # Create data_dict structure
        data_dict = {
            "data": torch.tensor(cont_data_matrix, dtype=torch.double),
            "mask_train": torch.tensor(mask_train, dtype=torch.double) if isinstance(mask_train, np.ndarray) else mask_train,
            "mask_test": torch.tensor(mask_test, dtype=torch.double) if isinstance(mask_test, np.ndarray) else mask_test,
            "mask_valid": torch.tensor(mask_valid, dtype=torch.double) if isinstance(mask_valid, np.ndarray) else mask_valid,
            "time_uni": time_uni,
            "fix_int": config.get("fix_int", True)
        }
        
        # Create LDS parameters
        data_dict["LDS_paras_trend"] = utils_BayOTIDE.make_LDS_paras_trend(config, data_dict)
        data_dict["LDS_paras_season"] = utils_BayOTIDE.make_LDS_paras_season(config, data_dict)
        
        # Create hyper dict
        hyper_dict = {
            "device": config.get("device", "cpu"),
            "K_trend": config["K_trend"],
            "K_season": config["K_season"],
            "n_season": config["n_season"],
            "K_bias": config["K_bias"],
            "v": config["v"],
            "a0": config["a0"],
            "b0": config["b0"],
            "DAMPING_U": config.get("DAMPING_U", 0.5),
            "DAMPING_W": config.get("DAMPING_W", 0.5),
            "DAMPING_tau": config.get("DAMPING_tau", 0.5),
        }
        
        # Create model
        self.model = model_BayOTIDE.BayTIDE(hyper_dict, data_dict)
        
        # Verify model data shape matches our expectations
        model_N, model_T = self.model.data.shape
        if model_N != self.N or model_T != self.T:
            if self.verbose:
                print(f"Warning: Model data shape ({model_N}, {model_T}) doesn't match expected ({self.N}, {self.T})")
                print(f"  This might indicate data was transposed. Adjusting expectations...")
            # Update our expectations to match the model
            self.N, self.T = model_N, model_T
        
        # Verify model's K dimension
        expected_K = self.model.K_trend + self.model.K_season * self.model.n_season + self.model.K_bias
        if self.model.K != expected_K:
            raise ValueError(f"Model K dimension mismatch: model.K={self.model.K}, expected={expected_K}")
        
        if self.verbose:
            print(f"Model initialized with K={self.model.K} factors (K_trend={self.model.K_trend}, "
                  f"K_season={self.model.K_season}, n_season={self.model.n_season}, K_bias={self.model.K_bias})")
        
        self.model.reset()
        
        # Initialize W (loading matrix) using SVD on first few timestamps
        # This must happen after model.reset() to ensure model.K is set correctly
        self._initialize_U()
    
    def _initialize_U(self):
        """Initialize W matrix (loading matrix) using SVD on initial data.
        
        Note: BayOTIDE uses functional decomposition: X = W @ U where:
        - W: (N, K) loading matrix (series x factors)
        - U: (K, T) temporal factors (factors x timestamps)
        - K = K_trend + K_season*n_season + K_bias
        
        We initialize W from SVD, ensuring it matches the model's expected K dimension.
        """
        import numpy as np
        import torch
        
        # Get expected K from model
        expected_K = self.model.K  # K_trend + K_season*n_season + K_bias
        
        # Use first few timestamps for initialization
        init_window = min(10, self.T)
        init_data = self.incomp_data[:, :init_window].copy()
        
        # Fill NaN with mean for SVD
        for i in range(self.N):
            series = init_data[i, :]
            if np.isnan(series).any():
                mean_val = np.nanmean(series)
                if np.isnan(mean_val):
                    mean_val = 0.0
                init_data[i, np.isnan(series)] = mean_val
        
        # Perform SVD: init_data is (N, init_window)
        # SVD gives: init_data = U @ diag(s) @ Vt
        # where U is (N, min(N, init_window)) - these are the loading vectors
        U, s, Vt = np.linalg.svd(init_data, full_matrices=False)
        
        # U has shape (N, min(N, init_window))
        # We want to extract expected_K factors
        K_to_use = min(expected_K, U.shape[1])
        
        if K_to_use < expected_K:
            # Pad with zeros if we don't have enough factors from SVD
            U_padded = np.zeros((self.N, expected_K))
            U_padded[:, :K_to_use] = U[:, :K_to_use]
            # Fill remaining with small random values
            U_padded[:, K_to_use:] = np.random.randn(self.N, expected_K - K_to_use) * 0.1
            W_init = U_padded
        else:
            # Use first expected_K factors
            W_init = U[:, :expected_K]
        
        # Ensure W_init has correct shape: (N, K)
        if W_init.shape != (self.N, expected_K):
            raise ValueError(f"W initialization shape {W_init.shape} doesn't match expected ({self.N}, {expected_K})")
        
        # Convert to torch and update model's post_W_m
        # post_W_m should be (N, K, 1)
        self.model.post_W_m = torch.tensor(W_init, dtype=torch.double).to(self.model.device).reshape(self.N, expected_K, 1)
        
        # Also ensure post_W_v has correct shape: (N, K, K)
        if self.model.post_W_v.shape != (self.N, expected_K, expected_K):
            self.model.post_W_v = torch.eye(expected_K, dtype=torch.double).reshape(1, expected_K, expected_K).repeat(self.N, 1, 1).to(self.model.device)
    
    def process_timestamp(self, observed_vector, timestamp_idx, missing_mask):
        """
        Process one timestamp of observed data.
        
        Parameters
        ----------
        observed_vector : np.ndarray
            Observed values at current timestamp (shape: N,). Missing values should be NaN.
        timestamp_idx : int
            Index of current timestamp (0-indexed).
        missing_mask : np.ndarray
            Boolean mask indicating which values are missing (shape: N,).
        """
        import numpy as np
        import torch
        
        # Ensure observed_vector is the right shape (N,)
        if isinstance(observed_vector, np.ndarray):
            if observed_vector.ndim > 1:
                observed_vector = observed_vector.flatten()
        else:
            observed_vector = np.array(observed_vector).flatten()
        
        # Convert to torch tensor and ensure correct shape
        observed_tensor = torch.tensor(observed_vector, dtype=torch.double).to(self.model.device)
        
        # Ensure it's 1D with shape (N,)
        if observed_tensor.ndim == 0:
            observed_tensor = observed_tensor.unsqueeze(0)
        elif observed_tensor.ndim > 1:
            observed_tensor = observed_tensor.squeeze()
        
        # Check model data shape: should be (N, T)
        # Note: model.data is initialized as (N, T) where N=series, T=timestamps
        data_shape = self.model.data.shape
        N_model, T_model = data_shape[0], data_shape[1]
        
        # Debug: print shapes if there's a mismatch
        if len(observed_tensor) != N_model:
            raise ValueError(
                f"Shape mismatch: observed_vector has {len(observed_tensor)} elements, "
                f"but model.data has {N_model} rows (series). "
                f"Model data shape: {data_shape}, Expected N={self.N}"
            )
        
        # Update model's data at this timestamp
        # model.data has shape (N, T), so we assign to column timestamp_idx
        # For streaming data, we may need to expand the data array if timestamp exceeds current size
        if timestamp_idx >= T_model:
            # Expand model's data array to accommodate new timestamp
            # Calculate how much to expand (add at least enough for this timestamp, plus some buffer)
            expansion_size = max(timestamp_idx - T_model + 1, 10)  # Add at least 10 more slots
            new_T = T_model + expansion_size
            
            # Store old T for copying state arrays
            old_T = T_model
            
            # Expand data array
            import torch
            if self.model.data.shape[1] < new_T:
                # Create expanded data array
                expanded_data = torch.zeros((N_model, new_T), dtype=self.model.data.dtype, device=self.model.data.device)
                expanded_data[:, :old_T] = self.model.data
                self.model.data = expanded_data
                
                # Expand mask arrays if they exist
                if hasattr(self.model, 'mask_train') and self.model.mask_train is not None:
                    expanded_mask_train = torch.zeros((N_model, new_T), dtype=self.model.mask_train.dtype, device=self.model.mask_train.device)
                    expanded_mask_train[:, :old_T] = self.model.mask_train
                    self.model.mask_train = expanded_mask_train
                
                # Update model's T dimension
                self.model.T = new_T
                
                # Expand state arrays (post_U_m, post_U_v, etc.) if they exist
                if hasattr(self.model, 'post_U_m') and self.model.post_U_m is not None:
                    K = self.model.post_U_m.shape[0]
                    expanded_U_m = torch.zeros((K, 1, new_T), dtype=self.model.post_U_m.dtype, device=self.model.post_U_m.device)
                    expanded_U_m[:, :, :old_T] = self.model.post_U_m
                    self.model.post_U_m = expanded_U_m
                
                if hasattr(self.model, 'post_U_v') and self.model.post_U_v is not None:
                    K = self.model.post_U_v.shape[0]
                    expanded_U_v = torch.zeros((K, K, new_T), dtype=self.model.post_U_v.dtype, device=self.model.post_U_v.device)
                    expanded_U_v[:, :, :old_T] = self.model.post_U_v
                    self.model.post_U_v = expanded_U_v
                
                # Expand time_uni array (normalized timestamps)
                if hasattr(self.model, 'time_uni') and self.model.time_uni is not None:
                    import numpy as np
                    # time_uni is normalized timestamps, typically np.linspace(0, 1, T) * time_scale
                    # We need to extend it to new_T, maintaining the same spacing
                    old_time_uni = self.model.time_uni
                    if len(old_time_uni) > 0:
                        # Calculate the step size from existing time_uni
                        if len(old_time_uni) > 1:
                            step = old_time_uni[1] - old_time_uni[0]
                            last_time = old_time_uni[-1]
                        else:
                            # Fallback: use default spacing based on original time_scale
                            # time_uni was created as np.linspace(0, 1, old_T) * time_scale
                            # So step = time_scale / (old_T - 1) if old_T > 1
                            if old_T > 1:
                                # Infer time_scale from the last value
                                time_scale = old_time_uni[-1] if len(old_time_uni) > 0 else 1.0
                                step = time_scale / (old_T - 1)
                            else:
                                step = 1.0 / new_T if new_T > 1 else 1.0
                            last_time = old_time_uni[0] if len(old_time_uni) > 0 else 0.0
                        
                        # Create extended time_uni - continue the sequence
                        num_new = new_T - old_T
                        new_times = np.linspace(last_time + step, last_time + step * num_new, num_new)
                        expanded_time_uni = np.concatenate([old_time_uni, new_times])
                        self.model.time_uni = expanded_time_uni
                    else:
                        # If time_uni is empty, create a new one
                        self.model.time_uni = np.linspace(0, 1, new_T)
                
                # Update T_model for this function
                T_model = new_T
        
        # Use direct assignment - ensure shapes match exactly
        # Check the actual shape of the slice to determine data orientation
        slice_shape = self.model.data[:, timestamp_idx].shape
        
        if slice_shape[0] == N_model:
            # Data is stored as (N, T) - correct orientation
            self.model.data[:, timestamp_idx] = observed_tensor
        elif slice_shape[0] == T_model and len(observed_tensor) == N_model:
            # Data is stored as (T, N) - transposed
            # Need to assign to row instead of column
            self.model.data[timestamp_idx, :] = observed_tensor
        else:
            raise RuntimeError(
                f"Shape mismatch when assigning data at timestamp {timestamp_idx}. "
                f"Model data shape: {self.model.data.shape}, "
                f"Slice shape (model.data[:, {timestamp_idx}]): {slice_shape}, "
                f"Observed tensor shape: {observed_tensor.shape}. "
                f"Expected: slice should be ({N_model},) and observed should be ({N_model},). "
                f"Model N={N_model}, T={T_model}"
            )
        
        # Update mask_train (use observed values as training)
        # Convert missing_mask to training mask (True = observed, False = missing)
        if isinstance(missing_mask, np.ndarray):
            train_mask = ~missing_mask
        else:
            train_mask = ~np.array(missing_mask)
        
        train_mask_tensor = torch.tensor(train_mask, dtype=torch.double).to(self.model.device)
        
        # Ensure correct shape
        if train_mask_tensor.ndim == 0:
            train_mask_tensor = train_mask_tensor.unsqueeze(0)
        elif train_mask_tensor.ndim > 1:
            train_mask_tensor = train_mask_tensor.squeeze()
        
        if len(train_mask_tensor) != N_model:
            raise ValueError(f"Mask size {len(train_mask_tensor)} doesn't match model N dimension {N_model}")
        
        # Use same orientation as data assignment
        mask_slice_shape = self.model.mask_train[:, timestamp_idx].shape
        if mask_slice_shape[0] == N_model:
            # Mask is stored as (N, T) - correct orientation
            self.model.mask_train[:, timestamp_idx] = train_mask_tensor
        elif mask_slice_shape[0] == T_model:
            # Mask is stored as (T, N) - transposed
            self.model.mask_train[timestamp_idx, :] = train_mask_tensor
        else:
            raise RuntimeError(
                f"Shape mismatch when assigning mask at timestamp {timestamp_idx}. "
                f"Mask slice shape: {mask_slice_shape}, "
                f"Train mask tensor shape: {train_mask_tensor.shape}"
            )
        
        # Process timestamp
        self.model.process_timestamp_streaming(timestamp_idx, INNER_ITER=self.INNER_ITER)
        
        self.current_timestamp = timestamp_idx
    
    def get_current_imputations(self):
        """
        Get current imputed values for all entries.
        
        Returns
        -------
        np.ndarray
            Imputed values (shape: N,).
        """
        import numpy as np
        
        if self.model is None:
            return np.full(self.N, np.nan)
        
        # Get predictions for current timestamp
        pred = self.model.get_current_imputations(T=self.current_timestamp)
        
        # Convert to numpy
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        
        return pred
    
    def smooth(self):
        """Run smoothing pass for improved accuracy."""
        if self.model is not None:
            self.model.smooth()
            self.model.post_update_U_after_smooth(0)
    
    def get_smoothed_imputations(self):
        """
        Get smoothed imputations after smoothing pass.
        
        Returns
        -------
        np.ndarray
            Smoothed imputations (shape: T x N).
        """
        import numpy as np
        
        if self.model is None:
            return np.full((self.T, self.N), np.nan)
        
        # Get predictions for all timestamps
        smoothed = []
        for t in range(self.T):
            pred = self.model.get_current_imputations(T=t)
            if isinstance(pred, torch.Tensor):
                pred = pred.detach().cpu().numpy()
            smoothed.append(pred)
        
        return np.array(smoothed)
    
    def reset(self):
        """Reset model state to initial conditions."""
        if self.model is not None:
            self.model.reset()
            self._initialize_U()
        self.current_timestamp = 0


if __name__ == "__main__":

    ts = TimeSeries()
    ts.load_series(imputegap.tools.utils.search_path("chlorine"))
    print(f"{ts.data.shape = }")

    # contaminate the time series with MCAR pattern
    ts_m = ts.Contamination.mcar(ts.data)

    imputed_data = recovBayOTIDE(ts.data, ts_m)

    from imputegap.recovery.imputation import Imputation

    imputer = Imputation.DeepLearning.BayOTIDE(ts_m)
    imputer.recov_data = imputed_data
    imputer.incomp_data = ts_m

    # compute and print the imputation metrics
    imputer.score(ts.data, imputed_data)
    ts.print_results(imputer.metrics)

    # plot the recovered time series
    ts.plot(input_data=ts.data, incomp_data=ts_m, recov_data=imputed_data, nbr_series=9, subplot=True, algorithm=imputer.algorithm, save_path="./imputegap_assets/imputation")
    ts.plot(input_data=ts.data, nbr_series=9,  save_path="./imputegap_assets/imputation")
    ts.plot(input_data=imputed_data, nbr_series=9,  save_path="./imputegap_assets/imputation")