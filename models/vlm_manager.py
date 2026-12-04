import json
import os

import h5py
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from layers.TimeSeries_To_Image import (
    time_series_to_irregular_aware_image_qwen_smart_pad,
    time_series_to_irregular_aware_image_zero_pad,
)


class VLMManager:
    def __init__(self, config):
        self.config = config
        self.vlm_type = config.vlm_type.lower()
        self.device = self._acquire_device()
        self.enable_embedding_preloaded = getattr(config, 'enable_embedding_preloaded', False)
        self.use_disk_loading = getattr(config, 'use_disk_loading', True)
        self._hdf5_handle = None
        self._embeddings_group = None

        if self.enable_embedding_preloaded:
            self._init_vlm_metadata_only()
            if self.use_disk_loading:
                self._init_hdf5_disk_mode()
            else:
                self._init_hdf5_memory_mode()
        else:
            self._init_vlm()

    def _acquire_device(self):
        if self.config.use_gpu and torch.cuda.is_available():
            return torch.device(f'cuda:{self.config.gpu}')
        print('Using CPU')
        return torch.device('cpu')

    @staticmethod
    def _is_timeimm_dataset(dataset_name):
        return str(dataset_name).lower() in {
            'fnspid', 'clustertrace', 'gdelt', 'cesnet', 'repohealth', 'epa_air'
        }

    def get_text_mode_suffix(self, dataset_name=None):
        dataset_name = self.config.dataset if dataset_name is None else dataset_name
        if not self._is_timeimm_dataset(dataset_name):
            return ''
        return f'_text{getattr(self.config, "timeimm_text_mode", "template")}'

    def _model_path(self):
        if self.vlm_type == 'deepseek-vl2':
            return getattr(self.config, 'deepseek_vl2_path', 'deepseek-ai/deepseek-vl2-tiny')
        return getattr(self.config, 'qwenvl_path', 'Qwen/Qwen2-VL-2B-Instruct')

    def _embedding_path(self):
        model_version = os.path.basename(os.path.normpath(self._model_path().rstrip('/')))
        layer_index = getattr(self.config, 'vlm_layer_index', -1)
        dataset_name = self.config.dataset
        base_dir = getattr(self.config, 'embedding_base_dir', './dataset_embeddings')
        text_suffix = self.get_text_mode_suffix(dataset_name)
        filename = f'{model_version}_layer{layer_index}_normchannel{text_suffix}_embeddings.h5'
        return os.path.join(base_dir, dataset_name, filename), layer_index

    def _init_vlm_metadata_only(self):
        model_path = self._model_path()
        config_path = os.path.join(model_path, 'config.json')
        if self.vlm_type == 'deepseek-vl2':
            self.hidden_size = 1280
            self.max_input_text_length = 4096
        elif self.vlm_type == 'qwenvl':
            self.hidden_size = 1536
            self.max_input_text_length = 32768
        else:
            raise ValueError(f'Unsupported VLM type: {self.vlm_type}')

        if os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as handle:
                    model_config = json.load(handle)
                if 'language_config' in model_config and 'hidden_size' in model_config['language_config']:
                    self.hidden_size = model_config['language_config']['hidden_size']
                elif 'hidden_size' in model_config:
                    self.hidden_size = model_config['hidden_size']
            except Exception:
                pass
        print(f'Preload mode: hidden_size = {self.hidden_size}')

    def _init_hdf5_disk_mode(self):
        hdf5_path, layer_index = self._embedding_path()
        if not os.path.exists(hdf5_path):
            raise FileNotFoundError(
                f'HDF5 file not found: {hdf5_path}\n'
                'Please run scripts/generate_embeddings.sh for this dataset first.'
            )
        self._hdf5_handle = h5py.File(hdf5_path, 'r', locking=False)
        self._embeddings_group = self._hdf5_handle['embeddings']
        print(f'HDF5 disk mode initialized: {hdf5_path}')
        print(f'VLM layer index: {layer_index}')

    def _init_hdf5_memory_mode(self):
        hdf5_path, layer_index = self._embedding_path()
        if not os.path.exists(hdf5_path):
            raise FileNotFoundError(
                f'HDF5 file not found: {hdf5_path}\n'
                'Please run scripts/generate_embeddings.sh for this dataset first.'
            )
        self.memory_cache = {}
        with h5py.File(hdf5_path, 'r') as hdf5_file:
            embeddings_group = hdf5_file['embeddings']
            for record_id in tqdm(embeddings_group.keys(), desc='Loading embeddings', leave=False):
                sample_group = embeddings_group[record_id]
                self.memory_cache[record_id] = {
                    'embedding': torch.from_numpy(sample_group['embedding'][:]).to(torch.float32),
                    'attention_mask': torch.from_numpy(sample_group['attention_mask'][:].astype(np.bool_)),
                }
        print(f'HDF5 memory mode initialized: {hdf5_path}, layer={layer_index}')

    def _init_vlm(self):
        if self.vlm_type == 'deepseek-vl2':
            self._init_deepseek_vl2()
        elif self.vlm_type == 'qwenvl':
            self._init_qwenvl()
        else:
            raise ValueError(f'Unsupported VLM type: {self.vlm_type}')

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        learnable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'VLM learnable parameters: {learnable_params:,}')

    def _init_deepseek_vl2(self):
        print('Initializing DeepSeek-VL2...')
        from deepseek_vl2.models import DeepseekVLV2ForCausalLM, DeepseekVLV2Processor

        model_path = self._model_path()
        self.processor = DeepseekVLV2Processor.from_pretrained(model_path)
        self.model = DeepseekVLV2ForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(self.device)
        if hasattr(self.model.config, 'language_config') and hasattr(self.model.config.language_config, 'hidden_size'):
            self.hidden_size = self.model.config.language_config.hidden_size
        elif hasattr(self.model.config, 'hidden_size'):
            self.hidden_size = self.model.config.hidden_size
        else:
            self.hidden_size = 1280
        self.max_input_text_length = 4096
        print(f'DeepSeek-VL2 initialized, hidden_size: {self.hidden_size}')

    def _init_qwenvl(self):
        print('Initializing Qwen2-VL...')
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        model_path = self._model_path()
        self.process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=28 * 28, max_pixels=1280 * 28 * 28)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.float16, trust_remote_code=True
        ).to(self.device)
        self.hidden_size = self.model.config.hidden_size
        self.max_input_text_length = 32768
        print(f'Qwen2-VL initialized, hidden_size: {self.hidden_size}')

    def process_inputs(self, batch_size, images, prompts, record_ids=None, dataset_name=None):
        if self.enable_embedding_preloaded:
            if self.use_disk_loading:
                return self._get_embeddings_from_disk(record_ids)
            return self._get_embeddings_from_memory(record_ids)
        if self.vlm_type == 'deepseek-vl2':
            return self._extract_deepseek_features(batch_size, images, prompts)
        if self.vlm_type == 'qwenvl':
            return self._extract_qwenvl_features(batch_size, images, prompts)
        raise ValueError(f'Unsupported VLM type: {self.vlm_type}')

    def _get_embeddings_from_disk(self, record_ids):
        batch_embeddings, batch_attention_masks = [], []
        for record_id in record_ids:
            rid = str(record_id)
            if rid not in self._embeddings_group:
                raise KeyError(f'Record {rid} not found in {self._hdf5_handle.filename}')
            sample_group = self._embeddings_group[rid]
            batch_embeddings.append(torch.from_numpy(sample_group['embedding'][:]).to(torch.float32))
            batch_attention_masks.append(torch.from_numpy(sample_group['attention_mask'][:].astype(np.bool_)))
        return self._pad_embedding_batch(batch_embeddings, batch_attention_masks)

    def _get_embeddings_from_memory(self, record_ids):
        batch_embeddings, batch_attention_masks = [], []
        for record_id in record_ids:
            sample = self.memory_cache[str(record_id)]
            batch_embeddings.append(sample['embedding'])
            batch_attention_masks.append(sample['attention_mask'])
        return self._pad_embedding_batch(batch_embeddings, batch_attention_masks)

    def _pad_embedding_batch(self, batch_embeddings, batch_attention_masks):
        from torch.nn.utils.rnn import pad_sequence

        embeddings = pad_sequence(batch_embeddings, batch_first=True).to(self.device)
        attention_mask = pad_sequence(batch_attention_masks, batch_first=True, padding_value=0).to(self.device)
        return embeddings, attention_mask

    def text_augmented_learner(self, x_enc, description, history, observed_mask=None):
        batch_size, seq_len, n_vars = x_enc.shape
        prompts = []
        for batch_idx in range(batch_size):
            var_missing_rates = []
            for var_idx in range(n_vars):
                if observed_mask is None:
                    missing_rate = 0.0
                else:
                    obs_count = observed_mask[batch_idx, :, var_idx].sum().item()
                    missing_rate = 1.0 - obs_count / seq_len if seq_len > 0 else 1.0
                var_missing_rates.append(missing_rate)

            overall_missing_rate = sum(var_missing_rates) / n_vars if n_vars > 0 else 0.0
            var_stats_parts = []
            for var_idx, missing_rate in enumerate(var_missing_rates):
                if missing_rate > 0.9:
                    continue
                valid_data = x_enc[batch_idx, :, var_idx]
                if observed_mask is not None:
                    valid_data = valid_data[observed_mask[batch_idx, :, var_idx].bool()]
                if len(valid_data) == 0:
                    continue
                var_stats_parts.append(
                    f'var{var_idx + 1}: range[{valid_data.min().item():.2f}-{valid_data.max().item():.2f}], '
                    f'mean={valid_data.mean().item():.2f}'
                )

            if var_stats_parts:
                var_statistics = 'key variables (missing rate <= 90%): ' + '; '.join(var_stats_parts)
            else:
                var_statistics = 'all variables have insufficient observed values for reliable summaries'

            image_description = (
                'The irregular time series is converted into a 3-channel image: '
                'Channel 0 contains observed values, Channel 1 contains observation masks, '
                'and Channel 2 contains temporal intervals between observations.'
            )
            task_description = self._task_description(description, history)
            prompt_parts = [
                f'Image: {image_description}',
                f'Dataset: {description.rstrip(". ")}',
                f'Task: {task_description.rstrip(". ")}',
                f'Statistics: Overall missing rate is {overall_missing_rate:.0%}, {var_statistics.rstrip(". ")}',
            ]
            prompt = '. '.join([part.rstrip('. ') for part in prompt_parts if part.strip()]) + '.'
            max_len = getattr(self, 'max_input_text_length', 4096)
            prompts.append(prompt[:max_len])
        return prompts

    def append_sample_notes(self, prompts, notes_text=None):
        if notes_text is None:
            return prompts
        if not self._is_timeimm_dataset(getattr(self.config, 'dataset', '')):
            return prompts
        text_mode = getattr(self.config, 'timeimm_text_mode', 'template')
        if text_mode == 'template':
            return prompts
        if text_mode != 'dataset_text':
            raise ValueError(f'Unsupported Time-IMM text mode: {text_mode}')

        max_notes = getattr(self.config, 'timeimm_max_notes', 8)
        max_chars = getattr(self.config, 'timeimm_max_note_chars', 1500)
        max_len = getattr(self, 'max_input_text_length', 4096)
        enriched = []
        for idx, _ in enumerate(prompts):
            notes = notes_text[idx] if idx < len(notes_text) else []
            clean_notes = []
            for note in notes[:max_notes]:
                note = str(note).replace('\n', ' ').strip()
                if note:
                    clean_notes.append(' '.join(note.split()))

            if clean_notes:
                note_block = ' '.join(clean_notes)[:max_chars]
                prompt = (
                    'Use the time-series image together with these historical text observations '
                    f'from the input window to forecast future values: {note_block}.'
                )
            else:
                prompt = (
                    'Use the time-series image to forecast future values. Historical text '
                    'observations from the input window are unavailable.'
                )
            enriched.append(prompt[:max_len])
        return enriched

    @staticmethod
    def _task_description(description, history):
        dataset_lower = description.lower()
        if 'physionet' in dataset_lower:
            return f'Forecast clinical values for the next 24 hours using the first {history} hours of ICU monitoring data.'
        if 'mimic' in dataset_lower:
            return f'Forecast clinical values for the next 24 hours using the initial {history} hours of electronic health records.'
        if 'human activity' in dataset_lower:
            return f'Forecast 3D sensor positions for the next 1000 milliseconds using the first {history} milliseconds of motion capture data.'
        if 'ushcn' in dataset_lower:
            return f'Forecast climate variables for the next month using the preceding {history} months of meteorological observations.'
        return f'Forecast future values using the observed history window of length {history}.'

    def vision_augmented_learner(self, x_enc, image_size, context_len, observed_tp=None, observed_mask=None):
        if self.vlm_type == 'qwenvl':
            images = time_series_to_irregular_aware_image_qwen_smart_pad(
                x_enc, context_len, observed_tp, observed_mask
            )
        else:
            images = time_series_to_irregular_aware_image_zero_pad(
                x_enc, image_size, context_len, observed_tp, observed_mask
            )
        return self._normalize_images(images)

    def _extract_deepseek_features(self, batch_size, images, prompts):
        pil_images = [self._uint8_tensor_to_pil(images[i].detach()) for i in range(batch_size)]
        prepared_list = []
        for idx in range(batch_size):
            content = f'<image>\n{prompts[idx]}'
            conversation = [
                {'role': '<|User|>', 'content': content},
                {'role': '<|Assistant|>', 'content': ''},
            ]
            prepared = self.processor(
                conversations=conversation,
                images=[pil_images[idx]],
                inference_mode=True,
                force_batchify=False,
                system_prompt='',
            )
            prepared_list.append(prepared)

        prepared = self.processor.batchify(prepared_list, padding='left').to(self.device)
        prepared.images_seq_mask = prepared.images_seq_mask.to(self.device, dtype=torch.bool)
        with torch.no_grad():
            inputs_embeds = self.model.prepare_inputs_embeds(**prepared)
            outputs = self.model.language(
                inputs_embeds=inputs_embeds,
                attention_mask=prepared.attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        layer_index = getattr(self.config, 'vlm_layer_index', -1)
        return outputs.hidden_states[layer_index], prepared.attention_mask

    def _extract_qwenvl_features(self, batch_size, images, prompts):
        pil_images = [self._uint8_tensor_to_pil(images[i].detach()) for i in range(batch_size)]
        vision_messages = []
        for image in pil_images:
            vision_messages.append([{
                'role': 'user',
                'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': 'placeholder'}],
            }])
        image_inputs, video_inputs = self.process_vision_info(vision_messages)

        texts = []
        for idx in range(batch_size):
            texts.append(
                '<|im_start|>user\n'
                '<|vision_start|><|image_pad|><|vision_end|>'
                f'{prompts[idx]}<|im_end|>\n'
                '<|im_start|>assistant\n'
            )

        inputs = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors='pt',
        ).to(self.device)
        if 'input_ids' in inputs:
            inputs['input_ids'] = inputs['input_ids'].long()
        if 'attention_mask' in inputs:
            inputs['attention_mask'] = inputs['attention_mask'].long()
        if 'image_grid_thw' in inputs:
            inputs['image_grid_thw'] = inputs['image_grid_thw'].long()
        if 'pixel_values' in inputs:
            inputs['pixel_values'] = inputs['pixel_values'].to(dtype=self.model.dtype)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        layer_index = getattr(self.config, 'vlm_layer_index', -1)
        return outputs.hidden_states[layer_index], inputs['attention_mask']

    @staticmethod
    def _normalize_images(images):
        min_vals = images.amin(dim=(2, 3), keepdim=True)
        max_vals = images.amax(dim=(2, 3), keepdim=True)
        channel_range = max_vals - min_vals
        scale = channel_range.clamp(min=1e-5)
        images = (images - min_vals) / scale
        constant_nonzero = (channel_range < 1e-5) & (max_vals > 0)
        images = torch.where(constant_nonzero, torch.ones_like(images), images)
        return (images * 255).clamp(0, 255).to(torch.uint8)

    @staticmethod
    def _uint8_tensor_to_pil(img_tensor):
        img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
        return Image.fromarray(img_np).convert('RGB')

    def __del__(self):
        if getattr(self, '_hdf5_handle', None) is not None:
            try:
                self._hdf5_handle.close()
            except Exception:
                pass
