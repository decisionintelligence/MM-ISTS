# parse_datasets.py - Dataset parsing utilities

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn import model_selection

import lib.utils as utils
from lib.physionet import *
from lib.person_activity import *
from lib.mimic import *
from lib.ushcn import *
from lib.timeimm import load_timeimm_chunks


_TIMEIMM_DATASET_DIRS = {
    "fnspid": "FNSPID",
    "clustertrace": "ClusterTrace",
    "gdelt": "GDELT",
    "cesnet": "CESNET",
    "repohealth": "RepoHealth",
    "epa_air": "EPA-Air",
}


_TIMEIMM_DEFAULTS = {
    "fnspid": {"history": 31, "pred_window": 31, "stride": 31, "time_unit": "days"},
    "clustertrace": {"history": 12, "pred_window": 12, "stride": 12, "time_unit": "hours"},
    "gdelt": {"history": 14, "pred_window": 14, "stride": 14, "time_unit": "days"},
    "cesnet": {"history": 7, "pred_window": 7, "stride": 7, "time_unit": "days"},
    "repohealth": {"history": 31, "pred_window": 31, "stride": 31, "time_unit": "days"},
    "epa_air": {"history": 7, "pred_window": 7, "stride": 7, "time_unit": "days"},
}


def _set_timeimm_defaults(args, dataset_name_lower):
    defaults = _TIMEIMM_DEFAULTS[dataset_name_lower]
    for key, value in defaults.items():
        setattr(args, key, value)



def _split_timeimm_chunks(chunks, split_method):
    if split_method == "instance":
        rec_ids = sorted({cid.rsplit("_chunk", 1)[0] for cid, *_ in chunks})
        seen_recs, test_recs = model_selection.train_test_split(
            rec_ids, train_size=0.8, random_state=42, shuffle=True
        )
        train_recs, val_recs = model_selection.train_test_split(
            seen_recs, train_size=0.75, random_state=42, shuffle=False
        )
        train_idx = [
            i for i, (cid, *_) in enumerate(chunks)
            if cid.rsplit("_chunk", 1)[0] in train_recs
        ]
        val_idx = [
            i for i, (cid, *_) in enumerate(chunks)
            if cid.rsplit("_chunk", 1)[0] in val_recs
        ]
        test_idx = [
            i for i, (cid, *_) in enumerate(chunks)
            if cid.rsplit("_chunk", 1)[0] in test_recs
        ]
        return train_idx, val_idx, test_idx

    if split_method == "sample":
        grouped = {}
        for i, (cid, *_) in enumerate(chunks):
            rec_id, idx_str = cid.rsplit("_chunk", 1)
            grouped.setdefault(rec_id, []).append((int(idx_str), i))

        train_idx, val_idx, test_idx = [], [], []
        for _, lst in grouped.items():
            lst.sort(key=lambda x: x[0])
            count = len(lst)
            train_end = int(count * 0.6)
            val_end = int(count * 0.8)
            train_idx += [i for _, i in lst[:train_end]]
            val_idx += [i for _, i in lst[train_end:val_end]]
            test_idx += [i for _, i in lst[val_end:]]
        return train_idx, val_idx, test_idx

    raise ValueError(f"Unknown split_method: {split_method}")


def _get_timeimm_length_stats(chunks, history):
    max_input_len = 0
    max_pred_len = 0
    input_lens = []
    for _, tt, _, _, _ in chunks:
        n_obs = (tt < history).sum().item()
        n_pred = (tt >= history).sum().item()
        max_input_len = max(max_input_len, n_obs)
        max_pred_len = max(max_pred_len, n_pred)
        input_lens.append(n_obs)
    median_len = int(np.median(input_lens)) if input_lens else 0
    return max_input_len, max_pred_len, median_len


def parse_datasets(args, length_stat=False, for_embedding=False):
    """
    Unified dataset parsing function
    
    Args:
        args: Configuration arguments
        length_stat: Whether to compute sequence length statistics
        for_embedding: Whether used for embedding generation
            - True: Low memory config (num_workers=0, pin_memory=False, shuffle=False)
            - False: High performance config (num_workers=10, pin_memory=True, shuffle=True)
    """
    
    device = args.device
    dataset_name = args.dataset
    
    if for_embedding:
        loader_kwargs = {
            'num_workers': 0,
            'pin_memory': False,
        }
        train_shuffle = False
    else:
        num_workers = getattr(args, 'num_workers', 6)
        loader_kwargs = {
            'num_workers': num_workers,
            'pin_memory': True,
        }
        train_shuffle = True

    # PhysioNet & MIMIC datasets
    if dataset_name in ["physionet", "mimic"]:

        irregular_root = getattr(args, "irregular_data_root", "./data/ir_dataset")
        if dataset_name == "physionet":
            total_dataset = PhysioNet(os.path.join(irregular_root, "physionet"), quantization=args.quantization,
                                      download=True, n_samples=args.n, device=torch.device("cpu"))
        elif dataset_name == "mimic":
            total_dataset = MIMIC(os.path.join(irregular_root, "mimic"), n_samples=args.n, device=torch.device("cpu"))

        total_dataset = [(record_id, tt, vals, mask, torch.lt(tt, args.history)) 
                        for n, (record_id, tt, vals, mask) in enumerate(total_dataset)]

        input_dim = total_dataset[0][2].size(-1)

        seen_data, test_data = model_selection.train_test_split(total_dataset, train_size=0.8, random_state=42, shuffle=True)
        train_data, val_data = model_selection.train_test_split(seen_data, train_size=0.75, random_state=42, shuffle=False)
        print("Dataset n_samples:", len(total_dataset), len(train_data), len(val_data), len(test_data))

        record_id, tt, vals, mask, mask_observed = train_data[0]

        batch_size = min(min(len(seen_data), args.batch_size), args.n)
        data_min, data_max, time_max = get_data_min_max(seen_data, torch.device("cpu"))

        if args.collate == 'indseq':
            collate_fn = variable_time_collate_series
        else:
            collate_fn = variable_time_collate_fn

        train_dataloader = DataLoader(
            train_data, batch_size=batch_size, shuffle=train_shuffle,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"),
                data_min=data_min, data_max=data_max, time_max=time_max))
        
        val_dataloader = DataLoader(
            val_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"),
                data_min=data_min, data_max=data_max, time_max=time_max))
        
        test_dataloader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"),
                data_min=data_min, data_max=data_max, time_max=time_max))

        data_objects = {
            "train_dataloader": utils.inf_generator(train_dataloader), 
            "val_dataloader": utils.inf_generator(val_dataloader),
            "test_dataloader": utils.inf_generator(test_dataloader),
            "input_dim": input_dim,
            "n_train_batches": len(train_dataloader),
            "n_val_batches": len(val_dataloader),
            "n_test_batches": len(test_dataloader),
            "data_max": data_max,
            "data_min": data_min,
            "time_max": time_max
        }

        if length_stat:
            max_input_len, max_pred_len, median_len = get_seq_length(args, total_dataset)
            data_objects["max_input_len"] = max_input_len.item()
            data_objects["max_pred_len"] = max_pred_len.item()
            data_objects["median_len"] = median_len.item()
            print(data_objects["max_input_len"], data_objects["max_pred_len"], data_objects["median_len"])

        return data_objects        

    # Activity dataset
    elif dataset_name == "activity":
        args.pred_window = 1000

        total_dataset = PersonActivity(os.path.join(getattr(args, "irregular_data_root", "./data/ir_dataset"), "activity"), n_samples=args.n, download=True, device=torch.device("cpu"))
        
        seen_data, test_data = model_selection.train_test_split(total_dataset, train_size=0.8, random_state=42, shuffle=True)
        train_data, val_data = model_selection.train_test_split(seen_data, train_size=0.75, random_state=42, shuffle=False)
        print("Dataset n_samples:", len(total_dataset), len(train_data), len(val_data), len(test_data))

        record_id, tt, vals, mask = train_data[0]
        input_dim = vals.size(-1)

        batch_size = min(min(len(seen_data), args.batch_size), args.n)
        data_min, data_max, _ = get_data_min_max(seen_data, torch.device("cpu"))
        time_max = torch.tensor(args.history + args.pred_window)

        if args.collate == 'indseq':
            collate_fn = variable_time_collate_series
        else:
            collate_fn = variable_time_collate_fn

        train_data = Activity_time_chunk(train_data, args, torch.device("cpu"))
        train_data = [(record_id, tt, vals, mask, torch.lt(tt, args.history)) 
                     for n, (record_id, tt, vals, mask) in enumerate(train_data)]
        
        val_data = Activity_time_chunk(val_data, args, torch.device("cpu"))
        val_data = [(record_id, tt, vals, mask, torch.lt(tt, args.history)) 
                   for n, (record_id, tt, vals, mask) in enumerate(val_data)]
        
        test_data = Activity_time_chunk(test_data, args, torch.device("cpu"))
        test_data = [(record_id, tt, vals, mask, torch.lt(tt, args.history)) 
                    for n, (record_id, tt, vals, mask) in enumerate(test_data)]
        
        batch_size = args.batch_size
        print("Dataset n_samples after time split:", len(train_data)+len(val_data)+len(test_data),
              len(train_data), len(val_data), len(test_data))
        
        train_dataloader = DataLoader(
            train_data, batch_size=batch_size, shuffle=train_shuffle,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"),
                data_min=data_min, data_max=data_max, time_max=time_max))
        
        val_dataloader = DataLoader(
            val_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"),
                data_min=data_min, data_max=data_max, time_max=time_max))
        
        test_dataloader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"),
                data_min=data_min, data_max=data_max, time_max=time_max))

        data_objects = {
            "train_dataloader": utils.inf_generator(train_dataloader), 
            "val_dataloader": utils.inf_generator(val_dataloader),
            "test_dataloader": utils.inf_generator(test_dataloader),
            "input_dim": input_dim,
            "n_train_batches": len(train_dataloader),
            "n_val_batches": len(val_dataloader),
            "n_test_batches": len(test_dataloader),
            "data_max": data_max,
            "data_min": data_min,
            "time_max": time_max
        }

        if length_stat:
            max_input_len, max_pred_len, median_len = Activity_get_seq_length(args, train_data+val_data+test_data)
            data_objects["max_input_len"] = max_input_len.item()
            data_objects["max_pred_len"] = max_pred_len.item()
            data_objects["median_len"] = median_len.item()
            print(data_objects["max_input_len"], data_objects["max_pred_len"], data_objects["median_len"])

        return data_objects
    
    # Time-IMM datasets
    elif dataset_name.lower() in _TIMEIMM_DATASET_DIRS:
        dataset_lower = dataset_name.lower()
        _set_timeimm_defaults(args, dataset_lower)

        timeimm_root = getattr(args, "timeimm_root", "./data/ir_dataset")
        dataset_dir = _TIMEIMM_DATASET_DIRS[dataset_lower]
        dataset_path = os.path.join(timeimm_root, dataset_dir)

        chunks, input_dim = load_timeimm_chunks(
            dataset_root=dataset_path,
            history=args.history,
            pred_window=args.pred_window,
            stride=args.stride,
            time_unit=getattr(args, "time_unit", "days"),
            unit_scale=getattr(args, "unit_scale", None),
            device=torch.device("cpu"),
        )

        if getattr(args, "n", int(1e8)) < len(chunks):
            chunks = chunks[:args.n]

        split_method = getattr(args, "split_method", "sample")
        train_idx, val_idx, test_idx = _split_timeimm_chunks(chunks, split_method)
        print(
            f"Time-IMM dataset: {dataset_dir}, history={args.history}, "
            f"pred_window={args.pred_window}, stride={args.stride}, "
            f"time_unit={args.time_unit}"
        )
        print(
            f"After chunking & splitting ({split_method}): train={len(train_idx)}, "
            f"val={len(val_idx)}, test={len(test_idx)}"
        )

        def timeimm_collate_fn(batch, args, time_max):
            record_ids = []
            observed_tp, observed_data, observed_mask = [], [], []
            predicted_tp, predicted_data, predicted_mask = [], [], []
            notes_text = []

            for rec_id, tt, vals, mask, texts in batch:
                record_ids.append(rec_id)
                hist_idx = torch.where(tt < args.history)[0]
                pred_idx = torch.where(tt >= args.history)[0]

                observed_tp.append(tt[hist_idx])
                observed_data.append(vals[hist_idx])
                observed_mask.append(mask[hist_idx])
                predicted_tp.append(tt[pred_idx])
                predicted_data.append(vals[pred_idx])
                predicted_mask.append(mask[pred_idx])
                notes_text.append([txt for _, txt in texts])

            observed_tp = pad_sequence(observed_tp, batch_first=True, padding_value=0.0)
            observed_data = pad_sequence(observed_data, batch_first=True, padding_value=0.0)
            observed_mask = pad_sequence(observed_mask, batch_first=True, padding_value=0.0)
            predicted_tp = pad_sequence(predicted_tp, batch_first=True, padding_value=0.0)
            predicted_data = pad_sequence(predicted_data, batch_first=True, padding_value=0.0)
            predicted_mask = pad_sequence(predicted_mask, batch_first=True, padding_value=0.0)

            observed_tp = utils.normalize_masked_tp(observed_tp, att_min=0.0, att_max=time_max)
            predicted_tp = utils.normalize_masked_tp(predicted_tp, att_min=0.0, att_max=time_max)

            # The existing image builder expects observed_tp to match [B, L, D].
            n_vars = observed_data.shape[-1]
            observed_tp = observed_tp.unsqueeze(-1).repeat(1, 1, n_vars)

            return {
                "record_ids": record_ids,
                "observed_data": observed_data,
                "observed_tp": observed_tp,
                "observed_mask": observed_mask,
                "data_to_predict": predicted_data,
                "tp_to_predict": predicted_tp,
                "mask_predicted_data": predicted_mask,
                "notes_text": notes_text,
            }

        train_data = [chunks[i] for i in train_idx]
        val_data = [chunks[i] for i in val_idx]
        test_data = [chunks[i] for i in test_idx]
        batch_size = args.batch_size
        time_max = torch.tensor(args.history + args.pred_window, dtype=torch.float32)

        train_dataloader = DataLoader(
            train_data, batch_size=batch_size, shuffle=train_shuffle,
            **loader_kwargs,
            collate_fn=lambda batch: timeimm_collate_fn(batch, args, time_max))

        val_dataloader = DataLoader(
            val_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: timeimm_collate_fn(batch, args, time_max))

        test_dataloader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: timeimm_collate_fn(batch, args, time_max))

        max_input_len, max_pred_len, median_len = _get_timeimm_length_stats(chunks, args.history)
        data_objects = {
            "train_dataloader": utils.inf_generator(train_dataloader),
            "val_dataloader": utils.inf_generator(val_dataloader),
            "test_dataloader": utils.inf_generator(test_dataloader),
            "input_dim": input_dim,
            "n_train_batches": len(train_dataloader),
            "n_val_batches": len(val_dataloader),
            "n_test_batches": len(test_dataloader),
            "time_max": time_max,
            "max_input_len": max_input_len,
            "max_pred_len": max_pred_len,
            "median_len": median_len,
        }

        if length_stat:
            print(max_input_len, max_pred_len, median_len)

        return data_objects

    # USHCN dataset
    elif dataset_name == "ushcn":
        args.n_months = 48
        args.pred_window = 1

        total_dataset = USHCN(os.path.join(getattr(args, "irregular_data_root", "./data/ir_dataset"), "ushcn"), n_samples=args.n, device=torch.device("cpu"))

        seen_data, test_data = model_selection.train_test_split(total_dataset, train_size=0.8, random_state=42, shuffle=True)
        train_data, val_data = model_selection.train_test_split(seen_data, train_size=0.75, random_state=42, shuffle=False)
        print("Dataset n_samples:", len(total_dataset), len(train_data), len(val_data), len(test_data))

        record_id, tt, vals, mask = train_data[0]
        input_dim = vals.size(-1)

        data_min, data_max, time_max = get_data_min_max(seen_data, torch.device("cpu"))

        if args.collate == 'indseq':
            collate_fn = USHCN_variable_time_collate_series
        else:
            collate_fn = USHCN_variable_time_collate_fn

        train_data = USHCN_time_chunk(train_data, args, torch.device("cpu"))
        train_data = [(record_id, tt, vals, mask, torch.lt(tt, args.history), t_bias) 
                     for n, (record_id, tt, vals, mask, t_bias) in enumerate(train_data)]
        
        val_data = USHCN_time_chunk(val_data, args, torch.device("cpu"))
        val_data = [(record_id, tt, vals, mask, torch.lt(tt, args.history), t_bias) 
                   for n, (record_id, tt, vals, mask, t_bias) in enumerate(val_data)]
        
        test_data = USHCN_time_chunk(test_data, args, torch.device("cpu"))
        test_data = [(record_id, tt, vals, mask, torch.lt(tt, args.history), t_bias) 
                    for n, (record_id, tt, vals, mask, t_bias) in enumerate(test_data)]
        
        batch_size = args.batch_size
        print("Dataset n_samples after time split:", len(train_data)+len(val_data)+len(test_data),
              len(train_data), len(val_data), len(test_data))
        
        train_dataloader = DataLoader(
            train_data, batch_size=batch_size, shuffle=train_shuffle,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"), 
                time_max=time_max, data_min=data_min, data_max=data_max))
        
        val_dataloader = DataLoader(
            val_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"), 
                time_max=time_max, data_min=data_min, data_max=data_max))
        
        test_dataloader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False,
            **loader_kwargs,
            collate_fn=lambda batch: collate_fn(batch, args, torch.device("cpu"), 
                time_max=time_max, data_min=data_min, data_max=data_max))

        data_objects = {
            "train_dataloader": utils.inf_generator(train_dataloader), 
            "val_dataloader": utils.inf_generator(val_dataloader),
            "test_dataloader": utils.inf_generator(test_dataloader),
            "input_dim": input_dim,
            "n_train_batches": len(train_dataloader),
            "n_val_batches": len(val_dataloader),
            "n_test_batches": len(test_dataloader),
            "data_max": data_max,
            "data_min": data_min,
            "time_max": time_max
        }

        if length_stat:
            max_input_len, max_pred_len, median_len = USHCN_get_seq_length(args, train_data+val_data+test_data)
            data_objects["max_input_len"] = max_input_len.item()
            data_objects["max_pred_len"] = max_pred_len.item()
            data_objects["median_len"] = median_len.item()
            print(data_objects["max_input_len"], data_objects["max_pred_len"], data_objects["median_len"])

        return data_objects