import argparse
import os
import sys
import tempfile
from contextlib import contextmanager

import h5py
import numpy as np
import torch
from tqdm import tqdm

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lib.parse_datasets import parse_datasets
from models.vlm_manager import VLMManager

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
    parser = argparse.ArgumentParser('Generate frozen MLLM embeddings for MM-ISTS')
    parser.add_argument('--dataset', type=str, default='physionet', choices=SUPPORTED_DATASETS)
    parser.add_argument('--output_dir', type=str, default='./dataset_embeddings')
    parser.add_argument('--irregular_data_root', type=str, default='./data/ir_dataset')
    parser.add_argument('--timeimm_root', type=str, default='./data/ir_dataset')
    parser.add_argument('--prompt_dir', type=str, default='./data/prompt')
    parser.add_argument('--vlm_type', type=str, default='qwenvl', choices=['qwenvl', 'deepseek-vl2'])
    parser.add_argument('--qwenvl_path', type=str, default='Qwen/Qwen2-VL-2B-Instruct')
    parser.add_argument('--deepseek_vl2_path', type=str, default='deepseek-ai/deepseek-vl2-tiny')
    parser.add_argument('--vlm_layer_index', type=int, default=-1)
    parser.add_argument('--image_size', type=int, default=384)
    parser.add_argument('--history', type=int, default=24)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--n', type=int, default=int(1e8))
    parser.add_argument('--quantization', type=float, default=0.0)
    parser.add_argument('--collate', type=str, default='indseq', choices=['indseq', 'union'])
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
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--content', type=str, default=None)
    return parser


def load_dataset_description(args):
    if args.content is not None:
        return
    prompt_file = os.path.join(args.prompt_dir, f'{args.dataset}.txt')
    try:
        with open(prompt_file, 'r', encoding='utf-8') as handle:
            args.content = handle.read().strip()
    except FileNotFoundError:
        args.content = f'Irregularly sampled time series dataset: {args.dataset}'


@contextmanager
def write_embedding_cache(path):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as work_dir:
        pending_path = os.path.join(work_dir, os.path.basename(path))
        with h5py.File(pending_path, 'w') as hdf5_file:
            yield hdf5_file
        os.replace(pending_path, path)


class DatasetEmbeddingGenerator:
    def __init__(self, config):
        self.config = config
        self.vlm_manager = VLMManager(config)

    def output_path(self, dataset_name, output_dir):
        model_path = self.config.deepseek_vl2_path if self.config.vlm_type == 'deepseek-vl2' else self.config.qwenvl_path
        model_version = os.path.basename(os.path.normpath(model_path.rstrip('/')))
        text_suffix = self.vlm_manager.get_text_mode_suffix(dataset_name)
        filename = f'{model_version}_layer{self.config.vlm_layer_index}_normchannel{text_suffix}_embeddings.h5'
        return os.path.join(output_dir, dataset_name, filename)

    def generate_hdf5(self, dataset_name, data_obj, output_dir):
        hdf5_path = self.output_path(dataset_name, output_dir)
        os.makedirs(os.path.dirname(hdf5_path), exist_ok=True)

        print('=' * 60)
        print(f'HDF5 output path: {hdf5_path}')
        print(f'VLM type: {self.config.vlm_type}')
        print(f'VLM layer index: {self.config.vlm_layer_index}')
        print('Image construction: three-channel irregularity-aware image')
        print(f'Text mode: {getattr(self.config, "timeimm_text_mode", "template")}')
        print('=' * 60)

        with write_embedding_cache(hdf5_path) as hdf5_file:
            embeddings_group = hdf5_file.create_group('embeddings')
            metadata_group = hdf5_file.create_group('metadata')
            for key, value in vars(self.config).items():
                if isinstance(value, (str, int, float, bool)):
                    metadata_group.attrs[key] = value

            all_record_ids = []
            total_written = 0
            for split in ['train', 'val', 'test']:
                dataloader = data_obj[f'{split}_dataloader']
                total_batches = data_obj.get(f'n_{split}_batches', 0)
                for _ in tqdm(range(total_batches), desc=f'Generate {split}'):
                    batch_dict = next(dataloader)
                    observed_data = batch_dict['observed_data']
                    observed_mask = batch_dict['observed_mask']
                    observed_tp = batch_dict['observed_tp']
                    record_ids = batch_dict['record_ids']
                    batch_size = observed_data.shape[0]

                    with torch.no_grad():
                        images = self.vlm_manager.vision_augmented_learner(
                            observed_data,
                            self.config.image_size,
                            self.config.history,
                            observed_tp,
                            observed_mask,
                        )
                        prompts = self.vlm_manager.text_augmented_learner(
                            observed_data,
                            self.config.content,
                            self.config.history,
                            observed_mask,
                        )
                        prompts = self.vlm_manager.append_sample_notes(prompts, batch_dict.get('notes_text'))
                        embeddings, attention_masks = self.vlm_manager.process_inputs(batch_size, images, prompts)

                    embeddings = embeddings.detach().cpu()
                    attention_masks = attention_masks.detach().cpu()
                    for idx in range(batch_size):
                        rid = str(record_ids[idx])
                        sample_group = embeddings_group.create_group(rid)
                        emb_np = embeddings[idx].float().numpy().astype(np.float32)
                        mask_np = attention_masks[idx].numpy().astype(np.bool_)
                        sample_group.create_dataset('embedding', data=emb_np, compression='gzip', compression_opts=4)
                        sample_group.create_dataset('attention_mask', data=mask_np, compression='gzip')
                        sample_group.attrs['record_id'] = rid
                        sample_group.attrs['split'] = split
                        sample_group.attrs['sequence_length'] = emb_np.shape[0]
                        sample_group.attrs['embedding_dim'] = emb_np.shape[1]
                        all_record_ids.append(rid)
                        total_written += 1

            metadata_group.create_dataset('record_ids', data=np.array(all_record_ids, dtype='S'), compression='gzip')
            metadata_group.attrs['total_samples'] = total_written
            metadata_group.attrs['creation_date'] = str(np.datetime64('now'))

        print('=' * 60)
        print(f'Embedding generation completed: {total_written} samples')
        print(f'File path: {hdf5_path}')
        print('=' * 60)
        return hdf5_path


def main():
    args = build_parser().parse_args()
    args.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu and torch.cuda.is_available() else 'cpu')
    args.enable_embedding_preloaded = False
    args.use_disk_loading = False
    args.embedding_base_dir = args.output_dir
    load_dataset_description(args)

    data_obj = parse_datasets(args, length_stat=True, for_embedding=True)
    args.enc_in = data_obj['input_dim']
    args.input_dim = data_obj['input_dim']
    args.median_len = data_obj['median_len']
    args.input_len = data_obj['max_input_len']
    args.pred_len = data_obj['max_pred_len']

    generator = DatasetEmbeddingGenerator(args)
    generator.generate_hdf5(args.dataset, data_obj, args.output_dir)


if __name__ == '__main__':
    main()
