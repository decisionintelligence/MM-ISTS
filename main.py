import argparse
import datetime
import hashlib
import os
import re
import sys
import time
import warnings

import numpy as np
import torch
import torch.optim as optim

sys.path.append('.')

import lib.utils as utils
from lib.evaluation import compute_all_losses, evaluation
from lib.parse_datasets import parse_datasets
from models.mm_ists import MM_ISTS

warnings.filterwarnings('ignore')

SUPPORTED_DATASETS = [
    'physionet', 'mimic', 'activity', 'ushcn',
    'fnspid', 'clustertrace', 'gdelt', 'cesnet', 'repohealth', 'epa_air',
]


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('yes', 'true', 't', 'y', '1'):
        return True
    if value in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def build_parser():
    parser = argparse.ArgumentParser('MM-ISTS forecasting')

    parser.add_argument('--dataset', type=str, default='physionet', choices=SUPPORTED_DATASETS)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--run_name', type=str, default=None)

    parser.add_argument('--irregular_data_root', type=str, default='./data/ir_dataset')
    parser.add_argument('--timeimm_root', type=str, default='./data/ir_dataset')
    parser.add_argument('--embedding_base_dir', type=str, default='./dataset_embeddings')
    parser.add_argument('--prompt_dir', type=str, default='./data/prompt')

    parser.add_argument('--n', type=int, default=int(1e8))
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--patience', type=int, default=10)

    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--d_ff', type=int, default=1024)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--n_te_layer', type=int, default=3)
    parser.add_argument('--n_st_layer', type=int, default=3)
    parser.add_argument('--qbe_num_layers', type=int, default=2)
    parser.add_argument('--qbe_num_heads', type=int, default=8)
    parser.add_argument('--history', type=int, default=24)
    parser.add_argument('--quantization', type=float, default=0.0)
    parser.add_argument('--collate', type=str, default='indseq', choices=['indseq', 'union'])

    parser.add_argument('--vlm_type', type=str, default='qwenvl', choices=['qwenvl', 'deepseek-vl2'])
    parser.add_argument('--qwenvl_path', type=str, default='Qwen/Qwen2-VL-2B-Instruct')
    parser.add_argument('--deepseek_vl2_path', type=str, default='deepseek-ai/deepseek-vl2-tiny')
    parser.add_argument('--vlm_layer_index', type=int, default=-1)
    parser.add_argument('--image_size', type=int, default=384)
    parser.add_argument('--enable_embedding_preloaded', type=str2bool, default=True)
    parser.add_argument('--use_disk_loading', type=str2bool, default=True)

    parser.add_argument('--split_method', type=str, default='sample', choices=['sample', 'instance'])
    parser.add_argument('--pred_window', type=int, default=24)
    parser.add_argument('--stride', type=int, default=24)
    parser.add_argument('--time_unit', type=str, default='days', choices=['seconds', 'minutes', 'hours', 'days', 'weeks', 'custom'])
    parser.add_argument('--unit_scale', type=float, default=None)
    parser.add_argument('--timeimm_text_mode', type=str, default='template', choices=['template', 'dataset_text'])
    parser.add_argument('--timeimm_max_notes', type=int, default=8)
    parser.add_argument('--timeimm_max_note_chars', type=int, default=1500)

    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--use_gpu', type=str2bool, default=True)
    parser.add_argument('--num_workers', type=int, default=6)
    parser.add_argument('--log_dir', type=str, default='./logs')
    parser.add_argument('--save_path', type=str, default='./save')
    parser.add_argument('--save_best', type=str2bool, default=True)
    parser.add_argument('--logmode', type=str, default='a')
    parser.add_argument('--content', type=str, default=None)
    return parser


def sanitize_filename(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '-', str(value))


def compact_filename_component(value, max_len=180, tail_len=80):
    value = sanitize_filename(value)
    if len(value) <= max_len:
        return value
    digest = hashlib.sha1(value.encode('utf-8')).hexdigest()[:10]
    tail = value[-tail_len:]
    head_len = max_len - len(digest) - len(tail) - 2
    return f'{value[:head_len]}_{digest}_{tail}'


def build_run_tag(args):
    parts = [
        args.vlm_type,
        f'layer{args.vlm_layer_index}',
        'normchannel',
        f'hist{args.history}',
        f'lr{args.lr:g}',
        f'bs{args.batch_size}',
        f'dm{args.d_model}',
        f'heads{args.n_heads}',
        f'te{args.n_te_layer}',
        f've{args.n_st_layer}',
        f'qbe{args.qbe_num_layers}',
        f'qbeh{args.qbe_num_heads}',
        f'drop{args.dropout:g}',
        f'text{getattr(args, "timeimm_text_mode", "template")}',
        f'seed{args.seed}',
        args.run_name,
    ]
    return sanitize_filename('_'.join(map(str, parts)))


def load_dataset_description(args):
    if args.content is not None:
        return
    prompt_file = os.path.join(args.prompt_dir, f'{args.dataset}.txt')
    try:
        with open(prompt_file, 'r', encoding='utf-8') as handle:
            args.content = handle.read().strip()
        print(f'Loaded dataset description: {prompt_file}')
    except FileNotFoundError:
        args.content = f'Irregularly sampled time series dataset: {args.dataset}'


def move_batch_to_device(batch_dict, device):
    for key, value in batch_dict.items():
        if isinstance(value, torch.Tensor):
            batch_dict[key] = value.to(device)
    return batch_dict


def train(args, data_obj):
    utils.setup_seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)

    log_path = os.path.join(args.log_dir, f'{args.dataset}_MM_ISTS_{args.file_run_tag}.log')
    logger = utils.get_logger(logpath=log_path, filepath=os.path.abspath(__file__), mode=args.logmode)
    logger.info('=' * 50)
    logger.info(f'Training started - seed {args.seed}')
    logger.info(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    logger.info(args)

    save_dir = os.path.join(args.save_path, args.dataset, 'MM_ISTS')
    if args.save_best:
        os.makedirs(save_dir, exist_ok=True)

    model = MM_ISTS(args).to(args.device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = np.inf
    best_iter = 0
    test_res = None
    num_batches = data_obj['n_train_batches']
    logger.info(f'n_train_batches: {num_batches}')

    for itr in range(args.epoch):
        start_time = time.time()
        model.train()
        for _ in range(num_batches):
            optimizer.zero_grad()
            batch_dict = utils.get_next_batch(data_obj['train_dataloader'])
            if args.use_gpu and torch.cuda.is_available():
                batch_dict = move_batch_to_device(batch_dict, args.device)
            train_res = compute_all_losses(model, batch_dict, args.dataset)
            train_res['loss'].backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_res = evaluation(model, data_obj['val_dataloader'], data_obj['n_val_batches'], args)
            if val_res['loss'] < best_val_loss:
                best_val_loss = val_res['loss']
                best_iter = itr
                test_res = evaluation(model, data_obj['test_dataloader'], data_obj['n_test_batches'], args)
                if args.save_best:
                    checkpoint_path = os.path.join(save_dir, f'best_model_{args.file_run_tag}.pt')
                    torch.save({
                        'epoch': itr,
                        'seed': args.seed,
                        'best_val_loss': best_val_loss,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'test_mse': test_res['mse'],
                        'test_rmse': test_res['rmse'],
                        'test_mae': test_res['mae'],
                        'test_mape': test_res['mape'],
                        'args': vars(args),
                    }, checkpoint_path)
                    logger.info(f'Saved best model to: {checkpoint_path}')

            logger.info(f'- Epoch {itr:03d}')
            logger.info(f"Train - Loss: {train_res['loss'].item():.5f}")
            logger.info(
                f"Val - Loss: {val_res['loss']:.5f}, MSE: {val_res['mse']:.5f}, "
                f"RMSE: {val_res['rmse']:.5f}, MAE: {val_res['mae']:.5f}"
            )
            if test_res:
                logger.info(
                    f"Test (best@{best_iter}) - MSE: {test_res['mse']:.5f}, "
                    f"RMSE: {test_res['rmse']:.5f}, MAE: {test_res['mae']:.5f}, "
                    f"MAPE: {test_res['mape'] * 100:.2f}%"
                )
            logger.info(f'Time: {time.time() - start_time:.2f}s')

        if itr - best_iter >= args.patience:
            logger.info(f'Early stopping at epoch {itr}')
            break

    logger.info('=' * 50)
    logger.info(f'Training completed - seed {args.seed}')
    logger.info(f'Best epoch: {best_iter}, Val loss: {best_val_loss:.5f}')
    if test_res:
        logger.info(
            f"Test - MSE: {test_res['mse']:.5f}, RMSE: {test_res['rmse']:.5f}, "
            f"MAE: {test_res['mae']:.5f}, MAPE: {test_res['mape'] * 100:.2f}%"
        )
    return test_res


def main():
    parser = build_parser()
    args = parser.parse_args()

    args.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu and torch.cuda.is_available() else 'cpu')
    args.PID = os.getpid()
    if args.run_name is None:
        args.run_name = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + f'_pid{args.PID}'
    load_dataset_description(args)

    print('PID, device:', args.PID, args.device)
    print('Loading dataset...')
    data_obj = parse_datasets(args, length_stat=True)
    args.enc_in = data_obj['input_dim']
    args.num_types = data_obj['input_dim']
    args.input_dim = data_obj['input_dim']
    args.median_len = data_obj['median_len']
    args.input_len = data_obj['max_input_len']
    args.pred_len = data_obj['max_pred_len']
    args.run_tag = build_run_tag(args)
    args.file_run_tag = compact_filename_component(args.run_tag)

    result = train(args, data_obj)
    print('\n' + '=' * 60)
    print('Training completed!')
    if result:
        print(
            f"Test - MSE: {result['mse']:.5f}, RMSE: {result['rmse']:.5f}, "
            f"MAE: {result['mae']:.5f}, MAPE: {result['mape'] * 100:.2f}%"
        )
    print('=' * 60 + '\n')


if __name__ == '__main__':
    main()
