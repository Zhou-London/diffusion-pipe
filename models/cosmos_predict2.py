# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os.path
import re

import torch
from torch import nn
import torch.nn.functional as F
import safetensors
import transformers
from transformers import T5TokenizerFast, T5EncoderModel, AutoTokenizer, AutoModelForCausalLM
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device

from models.base import BasePipeline, PreprocessMediaFile, make_contiguous
from models.cosmos_predict2_modeling import MiniTrainDIT, precompute_rope_cos_sin
from utils.common import load_state_dict, AUTOCAST_DTYPE, is_main_process, iterate_safetensors
from utils.offloading import ModelOffloader
from models.wan.vae2_1 import WanVAE_


KEEP_IN_HIGH_PRECISION = ['x_embedder', 't_embedder', 't_embedding_norm', 'final_layer']

MULTISCALE_LOSS_THRESHOLDS = [size * 0.9 for size in [1024]]
MULTISCALE_LOSS_THRESHOLDS.sort()


def count_blocks(state_dict_keys, prefix_string):
    count = 0
    while True:
        c = False
        for k in state_dict_keys:
            if k.startswith(prefix_string.format(count)):
                c = True
                break
        if c == False:
            break
        count += 1
    return count


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def _video_vae(pretrained_path=None, z_dim=None, device='cpu', **kwargs):
    """
    Autoencoder3d adapted from Stable Diffusion 1.x, 2.x and XL.
    """
    # params
    cfg = dict(
        dim=96,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0)
    cfg.update(**kwargs)

    # init model
    with torch.device('meta'):
        model = WanVAE_(**cfg)

    # load checkpoint
    model.load_state_dict(
        load_state_dict(pretrained_path), assign=True)

    return model


class WanVAE:
    def __init__(self,
                 z_dim=16,
                 vae_pth=None,
                 dtype=torch.float,
                 device="cpu"):
        self.dtype = dtype
        self.device = device

        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=dtype, device=device)
        self.std = torch.tensor(std, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.model = _video_vae(
            pretrained_path=vae_pth,
            z_dim=z_dim,
        ).eval().requires_grad_(False).to(device)


def vae_encode(tensor, vae):
    tensor = tensor*2 - 1
    return vae.model.encode(tensor, vae.scale)


def get_dit_config(state_dict, key_prefix=''):
    state_dict_keys = list(state_dict.keys())
    dit_config = {}
    dit_config["max_img_h"] = 1024
    dit_config["max_img_w"] = 1024
    dit_config["max_frames"] = 128
    concat_padding_mask = True
    dit_config["in_channels"] = (state_dict['{}x_embedder.proj.1.weight'.format(key_prefix)].shape[1] // 4) - int(concat_padding_mask)
    dit_config["out_channels"] = 16
    dit_config["patch_spatial"] = 2
    dit_config["patch_temporal"] = 1
    dit_config["model_channels"] = state_dict['{}x_embedder.proj.1.weight'.format(key_prefix)].shape[0]
    dit_config["concat_padding_mask"] = concat_padding_mask
    dit_config["crossattn_emb_channels"] = 1024
    dit_config["pos_emb_cls"] = "rope3d"
    dit_config["pos_emb_learnable"] = True
    dit_config["pos_emb_interpolation"] = "crop"
    dit_config["min_fps"] = 1
    dit_config["max_fps"] = 30

    dit_config["use_adaln_lora"] = True
    dit_config["adaln_lora_dim"] = 256
    dit_config["num_blocks"] = count_blocks(state_dict_keys, '{}blocks.'.format(key_prefix) + '{}.')
    if dit_config["model_channels"] == 2048:
        dit_config["num_heads"] = 16
    elif dit_config["model_channels"] == 5120:
        dit_config["num_heads"] = 40
    elif dit_config["model_channels"] == 1280:
        dit_config["num_heads"] = 20

    if dit_config["in_channels"] == 16:
        dit_config["extra_per_block_abs_pos_emb"] = False
        dit_config["rope_h_extrapolation_ratio"] = 4.0
        dit_config["rope_w_extrapolation_ratio"] = 4.0
        dit_config["rope_t_extrapolation_ratio"] = 1.0
    elif dit_config["in_channels"] == 17:
        dit_config["extra_per_block_abs_pos_emb"] = False
        dit_config["rope_h_extrapolation_ratio"] = 3.0
        dit_config["rope_w_extrapolation_ratio"] = 3.0
        dit_config["rope_t_extrapolation_ratio"] = 1.0

    dit_config["extra_h_extrapolation_ratio"] = 1.0
    dit_config["extra_w_extrapolation_ratio"] = 1.0
    dit_config["extra_t_extrapolation_ratio"] = 1.0
    dit_config["rope_enable_fps_modulation"] = False

    return dit_config


def _tokenize(tokenizer, prompts, max_length: int = 512, pad_to_multiple_of: int | None = None):
    if pad_to_multiple_of is None:
        encoding = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
    else:
        encoding = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            padding="longest",
            pad_to_multiple_of=pad_to_multiple_of,
            max_length=max_length,
        )
        if encoding.input_ids.shape[1] == 0:
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            bsz = len(prompts)
            encoding["input_ids"] = torch.full((bsz, pad_to_multiple_of), pad_id, dtype=torch.long)
            encoding["attention_mask"] = torch.zeros((bsz, pad_to_multiple_of), dtype=torch.long)
    mask = encoding.attention_mask
    empty_rows = mask.sum(dim=-1) == 0
    if empty_rows.any():
        mask[empty_rows, 0] = 1
    return encoding


def _fits_within(text: str, primary_tokenizer, secondary_tokenizer, max_length: int) -> bool:
    if len(primary_tokenizer.encode(text)) > max_length:
        return False
    if secondary_tokenizer is not primary_tokenizer and len(secondary_tokenizer.encode(text)) > max_length:
        return False
    return True


def _trim_caption_to_tag_boundary(
    prompt: str,
    primary_tokenizer,
    secondary_tokenizer,
    max_length: int = 512,
    delimiter: str = ", ",
) -> str:
    tags = prompt.split(delimiter)
    if len(tags) <= 1 or _fits_within(prompt, primary_tokenizer, secondary_tokenizer, max_length):
        return prompt
    low, high = 1, len(tags) - 1
    best = tags[0]
    while low <= high:
        mid = (low + high) // 2
        candidate = delimiter.join(tags[:mid])
        if _fits_within(candidate, primary_tokenizer, secondary_tokenizer, max_length):
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def _row_hit_max_length(encoding, max_length: int) -> torch.Tensor:
    if encoding.input_ids.shape[1] < max_length:
        return torch.zeros(encoding.input_ids.shape[0], dtype=torch.bool)
    return encoding.attention_mask[:, max_length - 1] != 0


def _tokenize_aligned_pair(
    primary_tokenizer,
    secondary_tokenizer,
    prompts,
    max_length: int = 512,
    primary_pad_to_multiple_of: int | None = None,
    secondary_pad_to_multiple_of: int | None = None,
):
    primary_enc = _tokenize(primary_tokenizer, prompts, max_length=max_length, pad_to_multiple_of=primary_pad_to_multiple_of)
    secondary_enc = _tokenize(secondary_tokenizer, prompts, max_length=max_length, pad_to_multiple_of=secondary_pad_to_multiple_of)
    at_limit = _row_hit_max_length(primary_enc, max_length) | _row_hit_max_length(secondary_enc, max_length)
    if not bool(at_limit.any()):
        return primary_enc, secondary_enc
    trimmed = list(prompts)
    changed = False
    for idx in at_limit.nonzero(as_tuple=False).flatten().tolist():
        updated = _trim_caption_to_tag_boundary(trimmed[idx], primary_tokenizer, secondary_tokenizer, max_length=max_length)
        if updated != trimmed[idx]:
            trimmed[idx] = updated
            changed = True
    if not changed:
        return primary_enc, secondary_enc
    primary_enc = _tokenize(primary_tokenizer, trimmed, max_length=max_length, pad_to_multiple_of=primary_pad_to_multiple_of)
    secondary_enc = _tokenize(secondary_tokenizer, trimmed, max_length=max_length, pad_to_multiple_of=secondary_pad_to_multiple_of)
    return primary_enc, secondary_enc


def _active_bucket_len(mask: torch.Tensor, multiple: int = 32, max_length: int = 512) -> int:
    active_cols = mask.any(dim=0).nonzero(as_tuple=False)
    last_active = int(active_cols[-1].item()) + 1 if active_cols.numel() > 0 else 1
    return min(max_length, max(multiple, ((last_active + multiple - 1) // multiple) * multiple))


@torch.compiler.disable
def _compute_text_embeddings(text_encoder, input_ids, attn_mask, is_generic_llm=False):
    # Run frozen text encoder in eager C++ cuBLAS/SDPA on dynamically trimmed 32-aligned tokens:
    # avoids ~130s of TorchInductor compilation stalls across text-length buckets while taking <4ms/step.
    input_ids = input_ids.to(text_encoder.device)
    attn_mask = attn_mask.to(text_encoder.device)
    outputs = text_encoder(input_ids=input_ids, attention_mask=attn_mask)
    return outputs.last_hidden_state.masked_fill(~attn_mask.to(torch.bool).unsqueeze(-1), 0)


class CosmosPredict2Pipeline(BasePipeline):
    name = 'cosmos_predict2'
    framerate = 16
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = [
        'Block',
        'TransformerBlock',  # LLM adapter
    ]

    def __init__(self, config):
        self.config = config
        self.model_config = self.config['model']
        base_lr = self.config.get('optimizer', {}).get('lr', None)
        if (
            self.model_config.get('llm_adapter_lr', base_lr) == 0
            and not self.config.get('adapter', {}).get('init_from_existing')
        ):
            # Avoid attaching 42 dead zero-output LoRA modules to frozen LLMAdapter
            self.adapter_target_modules = ['Block']
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        dtype = self.model_config['dtype']
        self.cache_text_embeddings = self.model_config.get('cache_text_embeddings', True)
        self.multiscale_loss_weight = self.model_config.get('multiscale_loss_weight', None)

        # This isn't a nn.Module.
        self.vae = WanVAE(
            vae_pth=self.model_config['vae_path'],
            device='cpu',
            dtype=dtype,
        )
        # These need to be on the device the VAE will be moved to during caching.
        self.vae.mean = self.vae.mean.to('cuda')
        self.vae.std = self.vae.std.to('cuda')
        self.vae.scale = [self.vae.mean, 1.0 / self.vae.std]

        self.is_generic_llm = False
        self.t5_tokenizer = T5TokenizerFast(
            vocab_file='configs/t5_old/spiece.model',
            tokenizer_file='configs/t5_old/tokenizer.json',
        )

        if 't5_path' in self.model_config:
            self.tokenizer = self.t5_tokenizer
            t5_state_dict = load_state_dict(self.model_config['t5_path'])
            if self.model_config.get('text_encoder_nf4', False):
                quantization_config = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=dtype,
                )
            else:
                quantization_config = None
            self.text_encoder = T5EncoderModel.from_pretrained(
                None,
                config='configs/t5_old/config.json',
                state_dict=t5_state_dict,
                torch_dtype='auto',
                local_files_only=True,
                quantization_config=quantization_config,
            )
            if quantization_config is None and self.model_config.get('text_encoder_fp8', False):
                for name, p in self.text_encoder.named_parameters():
                    if p.ndim == 2 and not ('shared' in name or 'relative_attention_bias' in name):
                        p.data = p.data.to(torch.float8_e4m3fn)
        elif 'llm_path' in self.model_config:
            llm_path = self.model_config['llm_path']
            if os.path.isdir(llm_path):
                # generic Transformers LLM
                self.tokenizer = AutoTokenizer.from_pretrained(llm_path, local_files_only=True)
                text_encoder = AutoModelForCausalLM.from_pretrained(llm_path, dtype=dtype, local_files_only=True)
            else:
                # assume Qwen3-0.6b (Anima)
                self.tokenizer = AutoTokenizer.from_pretrained('configs/qwen3_06b', local_files_only=True)
                llm_config = transformers.Qwen3Config.from_pretrained('configs/qwen3_06b', local_files_only=True)
                with init_empty_weights():
                    text_encoder = transformers.Qwen3ForCausalLM(llm_config)
                for key, tensor in iterate_safetensors(llm_path):
                    set_module_tensor_to_device(text_encoder, key, device='cpu', dtype=dtype, value=tensor)
            self.text_encoder = text_encoder.model
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.text_encoder.config.use_cache = False
            self.is_generic_llm = True
            # text encoder is different from Cosmos, use a different cache dir
            self.name = 'anima'
        else:
            raise RuntimeError('Missing text encoder path')

        self.text_encoder.requires_grad_(False)

    def load_diffusion_model(self):
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)

        state_dict = load_state_dict(self.model_config['transformer_path'])
        new_state_dict = {}
        for k, v in state_dict.items():
            # Remove prefixes
            k = re.sub(r'^net\.', '', k)  # Cosmos2 original
            k = re.sub(r'^model\.diffusion_model\.', '', k)  # native ComfyUI
            new_state_dict[k] = v
        state_dict = new_state_dict

        dit_config = get_dit_config(state_dict)

        if 'llm_adapter_path' in self.model_config:
            self.use_llm_adapter = True
            dit_config['use_llm_adapter'] = True
            llm_adapter_state_dict = {
                k: v.to(dtype)
                for k, v in load_state_dict(self.model_config['llm_adapter_path']).items()
            }
        elif 'llm_adapter.out_proj.weight' in state_dict:
            self.use_llm_adapter = True
            dit_config['use_llm_adapter'] = True
            llm_adapter_state_dict = None  # llm_adapter gets loaded as part of the DiT
        else:
            self.use_llm_adapter = False

        with init_empty_weights():
            transformer = MiniTrainDIT(**dit_config)
            for name, p in transformer.named_parameters():
                if name not in state_dict:
                    continue
                dtype_to_use = dtype if (any(keyword in name for keyword in KEEP_IN_HIGH_PRECISION) or p.ndim == 1) else transformer_dtype
                set_module_tensor_to_device(transformer, name, device='cpu', dtype=dtype_to_use, value=state_dict[name])

        if self.use_llm_adapter and llm_adapter_state_dict is not None:
            llm_adapter = transformer.llm_adapter
            for name, p in llm_adapter.named_parameters():
                dtype_to_use = dtype if (any(keyword in name for keyword in KEEP_IN_HIGH_PRECISION) or p.ndim == 1) else transformer_dtype
                set_module_tensor_to_device(llm_adapter, name, device='cpu', dtype=dtype_to_use, value=llm_adapter_state_dict[name])

        self.transformer = transformer
        for block in self.transformer.blocks:
            block.cross_attn.cross_attn_pad_to = 512
        self.transformer.train()
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    def configure_adapter(self, adapter_config):
        base_lr = self.config.get('optimizer', {}).get('lr', None)
        if (
            self.model_config.get('llm_adapter_lr', base_lr) == 0
            and not adapter_config.get('init_from_existing')
        ):
            # Explicitly exclude `llm_adapter` because PEFT suffix-matches `blocks.0.self_attn.q_proj`
            # against `llm_adapter.blocks.0.self_attn.q_proj` unless excluded!
            excl = list(adapter_config.get('exclude_modules') or ())
            if 'llm_adapter' not in excl:
                excl.append('llm_adapter')
            adapter_config = {**adapter_config, 'exclude_modules': excl}
        super().configure_adapter(adapter_config)
        # Freeze zero-lr parameter groups immediately so to_layers() and torch.compile() see exact requires_grad flags
        base_lr = self.config.get('optimizer', {}).get('lr', None)
        group_lrs = (
            ('llm_adapter', self.model_config.get('llm_adapter_lr', base_lr)),
            ('.self_attn', self.model_config.get('self_attn_lr', base_lr)),
            ('.cross_attn', self.model_config.get('cross_attn_lr', base_lr)),
            ('.mlp', self.model_config.get('mlp_lr', base_lr)),
            ('.adaln_modulation', self.model_config.get('mod_lr', base_lr)),
        )
        for p in self.transformer.parameters():
            if not p.requires_grad:
                continue
            name = getattr(p, 'original_name', '')
            for key, lr in group_lrs:
                if key in name:
                    if lr == 0:
                        p.requires_grad_(False)
                    break
            else:
                if base_lr == 0:
                    p.requires_grad_(False)
        from utils.fused_lora import fuse_cosmos_blocks
        fuse_cosmos_blocks(self.transformer, fp8_matmul=bool(self.model_config.get('fp8_matmul', False)))

    def get_vae(self):
        return self.vae.model

    def get_text_encoders(self):
        if self.cache_text_embeddings:
            return [self.text_encoder]
        else:
            return []

    def save_adapter(self, save_dir, peft_state_dict):
        self.peft_config.save_pretrained(save_dir)
        # ComfyUI format.
        peft_state_dict = {'diffusion_model.'+k: v for k, v in peft_state_dict.items()}
        safetensors.torch.save_file(peft_state_dict, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})

    def save_model(self, save_dir, state_dict):
        state_dict = {'net.'+k: v for k, v in state_dict.items()}
        safetensors.torch.save_file(state_dict, save_dir / 'model.safetensors', metadata={'format': 'pt'})

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(
            self.config,
            support_video=True,
            framerate=self.framerate,
        )

    def get_call_vae_fn(self, vae):
        def fn(tensor):
            p = next(vae.parameters())
            tensor = tensor.to(p.device, p.dtype)
            latents = vae_encode(tensor, self.vae)
            return {'latents': latents}
        return fn

    def get_call_text_encoder_fn(self, text_encoder):
        def fn(captions, is_video):
            # args are lists
            batch_encoding, t5_batch_encoding = _tokenize_aligned_pair(self.tokenizer, self.t5_tokenizer, captions)
            encoded_text = _compute_text_embeddings(self.text_encoder, batch_encoding.input_ids, batch_encoding.attention_mask)
            return {'prompt_embeds': encoded_text, 'attn_mask': batch_encoding.attention_mask, 't5_input_ids': t5_batch_encoding.input_ids, 't5_attn_mask': t5_batch_encoding.attention_mask}
        return fn

    # Note to myself / future readers:
    # The timestep sampling, input construction, and loss function have a different formulation here than how Nvidia does it
    # in the official code. It wasn't obvious at first, but if you work through the math you will see the this model is just
    # a standard rectified flow model, the same as Flux, SD3, Lumina 2, etc. The ONLY difference is that in the way Nvidia
    # formulated it, you end up with an effective loss weighting of t**2 + (1-t)**2. This is a quadratic that is 1 at the endpoints
    # t=0 and t=1, and 0.5 at t=0.5. So, the middle timesteps are downweighted slightly. I left out this weighting because I don't
    # see any justification or point to doing it. As such, everything here aligns with the other rectified flow models.
    def prepare_inputs(self, inputs, timestep_quantile=None):
        raw_latents = inputs['latents']
        mask = inputs['mask']

        # Qwen3 runs under `@torch.compiler.disable` so 32-token dynamic padding has zero compile cost;
        # LLMAdapter compiles cleanly and uses 128-token buckets ({128, 256, 384, 512}) before padding back to 512.
        qwen_bucket_multiple = 32
        t5_bucket_multiple = 128
        if self.cache_text_embeddings:
            prompt_embeds, attn_mask, t5_input_ids, t5_attn_mask = (
                inputs['prompt_embeds'],
                inputs['attn_mask'],
                inputs['t5_input_ids'],
                inputs['t5_attn_mask'],
            )
            q_len = _active_bucket_len(attn_mask, t5_bucket_multiple, prompt_embeds.shape[1])
            prompt_embeds = prompt_embeds[:, :q_len]
            attn_mask = attn_mask[:, :q_len]
            t5_len = _active_bucket_len(t5_attn_mask, t5_bucket_multiple, t5_input_ids.shape[1])
            t5_input_ids = t5_input_ids[:, :t5_len]
            t5_attn_mask = t5_attn_mask[:, :t5_len]
            prompt_embeds_or_batch_encoding = (prompt_embeds, attn_mask, t5_input_ids, t5_attn_mask)
        else:
            captions = inputs['caption']
            batch_encoding, t5_batch_encoding = _tokenize_aligned_pair(
                self.tokenizer,
                self.t5_tokenizer,
                captions,
                primary_pad_to_multiple_of=qwen_bucket_multiple,
                secondary_pad_to_multiple_of=t5_bucket_multiple,
            )
            prompt_embeds_or_batch_encoding = (batch_encoding.input_ids, batch_encoding.attention_mask, t5_batch_encoding.input_ids, t5_batch_encoding.attention_mask)

        bs, channels, num_frames, h, w = raw_latents.shape

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)  # make mask same number of dims as target

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile))
        else:
            t = dist.sample((bs,))

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)
        elif shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)

        # On single-stage CUDA runs, transfer compact bf16 latents asynchronously before upcasting to fp32
        # and sample Gaussian noise on GPU (4x less PCIe DMA, zero CPU Box-Muller RNG overhead).
        # Keep 1D `t` on CPU so BatchRecorder can read `t.tolist()` without triggering a CUDA stream sync.
        use_cuda_latents = (
            int(self.config.get('pipeline_stages', 1)) == 1
            and torch.cuda.is_available()
        )
        if use_cuda_latents:
            latents = raw_latents.to(device='cuda', non_blocking=True).float()
            t_expanded = t.to(device=latents.device, non_blocking=True).view(-1, 1, 1, 1, 1)
            t_feature = t.view(-1, 1)
        else:
            latents = raw_latents.float()
            t = t.to(latents.device)
            t_expanded = t.view(-1, 1, 1, 1, 1)
            t_feature = t.view(-1, 1)

        noise = torch.randn_like(latents)
        noisy_latents = (1 - t_expanded)*latents + t_expanded*noise
        target = noise - latents

        return (noisy_latents, t_feature, *prompt_embeds_or_batch_encoding), (target, mask)

    def to_layers(self):
        transformer = self.transformer
        text_encoder = None if self.cache_text_embeddings else self.text_encoder
        pipeline_stages = int(self.config.get('pipeline_stages', 1))
        layers = [
            InitialLayer(transformer, text_encoder, self.is_generic_llm, pipeline_stages=pipeline_stages),
            LLMAdapterLayer(transformer.llm_adapter if self.use_llm_adapter else None),
        ]
        for i, block in enumerate(transformer.blocks):
            layers.append(TransformerLayer(block, i, self.offloader))
        layers.append(FinalLayer(transformer))
        return layers

    def enable_block_swap(self, blocks_to_swap):
        transformer = self.transformer
        blocks = transformer.blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        transformer.blocks = None
        transformer.to('cuda')
        transformer.blocks = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()

    def get_param_groups(self, parameters):
        base_params, self_attn_params, cross_attn_params, mlp_params, mod_params, llm_adapter_params = [], [], [], [], [], []
        for p in parameters:
            name = p.original_name
            if 'llm_adapter' in name:
                llm_adapter_params.append(p)
            elif '.self_attn' in name:
                self_attn_params.append(p)
            elif '.cross_attn' in name:
                cross_attn_params.append(p)
            elif '.mlp' in name:
                mlp_params.append(p)
            elif '.adaln_modulation' in name:
                mod_params.append(p)
            else:
                base_params.append(p)

        base_lr = self.config['optimizer'].get('lr', None)
        self_attn_lr = self.model_config.get('self_attn_lr', base_lr)
        cross_attn_lr = self.model_config.get('cross_attn_lr', base_lr)
        mlp_lr = self.model_config.get('mlp_lr', base_lr)
        mod_lr = self.model_config.get('mod_lr', base_lr)
        llm_adapter_lr = self.model_config.get('llm_adapter_lr', base_lr)

        if is_main_process():
            print(f'Using base_lr={base_lr}, self_attn_lr={self_attn_lr}, cross_attn_lr={cross_attn_lr}, mlp_lr={mlp_lr}, mod_lr={mod_lr}, llm_adapter_lr={llm_adapter_lr}')
            print(f'Num base params: {len(base_params)}')
            print(f'Num self_attn params: {len(self_attn_params)}')
            print(f'Num cross_attn params: {len(cross_attn_params)}')
            print(f'Num mlp params: {len(mlp_params)}')
            print(f'Num mod params: {len(mod_params)}')
            print(f'Num llm_adapter params: {len(llm_adapter_params)}')

        param_groups = []
        for lr, params in [(base_lr, base_params), (self_attn_lr, self_attn_params), (cross_attn_lr, cross_attn_params), (mlp_lr, mlp_params), (mod_lr, mod_params), (llm_adapter_lr, llm_adapter_params)]:
            if lr == 0:
                for p in params:
                    p.requires_grad_(False)
            elif len(params) > 0:
                param_groups.append({'params': params, 'lr': lr})

        return param_groups

    def get_loss_fn(self):
        def loss_fn(output, label):
            target, mask = label
            with torch.autocast('cuda', enabled=False):
                output = output.to(torch.float32)
                target = target.to(output.device, torch.float32)
                if 'huber_delta' in self.config:
                    loss = F.huber_loss(output, target, reduction='none', delta=self.config['huber_delta'])
                elif 'smooth_l1_beta' in self.config:
                    loss = F.smooth_l1_loss(output, target, reduction='none', beta=self.config['smooth_l1_beta'])
                else:
                    loss = F.mse_loss(output, target, reduction='none')
                # empty tensor means no masking
                if mask.numel() > 0:
                    mask = mask.to(output.device, torch.float32)
                    loss *= mask
                loss = loss.mean()

                if weight := self.multiscale_loss_weight:
                    assert output.ndim == 5 and target.ndim == 5
                    output = output.squeeze(2)
                    target = target.squeeze(2)
                    terms = [loss]
                    total_weight = 1.0
                    h, w = target.shape[-2:]
                    side_length = math.sqrt(h*w) * 8
                    for thresh in MULTISCALE_LOSS_THRESHOLDS:
                        if side_length >= thresh:
                            output = F.avg_pool2d(output, 2)
                            target = F.avg_pool2d(target, 2)
                            additional_loss = F.mse_loss(output, target) * weight
                            terms.append(additional_loss)
                            total_weight += weight
                        else:
                            break
                    loss = sum(terms) / total_weight

            return loss
        return loss_fn


class InitialLayer(nn.Module):
    def __init__(self, model, text_encoder, is_generic_llm, pipeline_stages: int = 1):
        super().__init__()
        self.x_embedder = model.x_embedder
        self.pos_embedder = model.pos_embedder
        if model.extra_per_block_abs_pos_emb:
            self.extra_pos_embedder = model.extra_pos_embedder
        self.t_embedder = model.t_embedder
        self.t_embedding_norm = model.t_embedding_norm
        self.text_encoder = text_encoder
        self.model = [model]
        self.is_generic_llm = is_generic_llm
        self.pipeline_stages = pipeline_stages

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_C_T_H_W, timesteps_B_T, *prompt_embeds_or_batch_encoding = inputs

        if torch.is_floating_point(prompt_embeds_or_batch_encoding[0]):
            crossattn_emb, attn_mask, t5_input_ids, t5_attn_mask = prompt_embeds_or_batch_encoding
        else:
            with torch.no_grad():
                input_ids, attn_mask, t5_input_ids, t5_attn_mask = prompt_embeds_or_batch_encoding
                crossattn_emb = _compute_text_embeddings(self.text_encoder, input_ids, attn_mask, is_generic_llm=self.is_generic_llm)

        padding_mask = torch.zeros(x_B_C_T_H_W.shape[0], 1, x_B_C_T_H_W.shape[3], x_B_C_T_H_W.shape[4], dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)
        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D = self.model[0].prepare_embedded_sequence(
            x_B_C_T_H_W,
            fps=None,
            padding_mask=padding_mask,
        )
        assert extra_pos_emb_B_T_H_W_D_or_T_H_W_B_D is None
        assert rope_emb_L_1_1_D is not None
        rope_dtype = AUTOCAST_DTYPE if x_B_T_H_W_D.is_cuda else x_B_T_H_W_D.dtype
        rope_cos_sin = precompute_rope_cos_sin(rope_emb_L_1_1_D, rope_dtype)

        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)
        t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        outputs = make_contiguous(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, t5_input_ids, attn_mask, t5_attn_mask, rope_cos_sin, adaln_lora_B_T_3D, timesteps_B_T)
        if self.pipeline_stages > 1:
            for tensor in outputs:
                if torch.is_floating_point(tensor):
                    tensor.requires_grad_(True)
        elif torch.is_grad_enabled() and not outputs[0].requires_grad:
            # Ensure x_B_T_H_W_D carries requires_grad=True so activation checkpointing on Block_0 engages;
            # leave frozen conditioning tensors (crossattn_emb, rope_cos_sin, t_embedding, timesteps) detached.
            outputs[0].requires_grad_(True)
        return outputs


class LLMAdapterLayer(nn.Module):
    def __init__(self, llm_adapter, target_seq_len: int = 512):
        super().__init__()
        self.llm_adapter = llm_adapter
        self.target_seq_len = target_seq_len

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, t5_input_ids, attn_mask, t5_attn_mask, rope_emb_L_1_1_D, adaln_lora_B_T_3D, timesteps_B_T = inputs

        if self.llm_adapter is not None:
            grad_needed = torch.is_grad_enabled() and (
                crossattn_emb.requires_grad or any(p.requires_grad for p in self.llm_adapter.parameters())
            )
            with torch.set_grad_enabled(grad_needed):
                crossattn_emb = self.llm_adapter(
                    source_hidden_states=crossattn_emb,
                    target_input_ids=t5_input_ids,
                    target_attention_mask=t5_attn_mask,
                    source_attention_mask=attn_mask,
                )
                crossattn_emb = crossattn_emb.masked_fill(~t5_attn_mask.to(torch.bool).unsqueeze(-1), 0)
                if self.target_seq_len > crossattn_emb.shape[1]:
                    # Pad back to static 512 once after LLMAdapter so all 28 DiT blocks receive invariant
                    # [B, 512, D] shape (zero TorchDynamo recompilations) with exact unmasked Softmax zero-key count.
                    crossattn_emb = F.pad(crossattn_emb, (0, 0, 0, self.target_seq_len - crossattn_emb.shape[1]))

        return make_contiguous(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, rope_emb_L_1_1_D, adaln_lora_B_T_3D, timesteps_B_T)


class TransformerLayer(nn.Module):
    def __init__(self, block, block_idx, offloader):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, rope_emb_L_1_1_D, adaln_lora_B_T_3D, timesteps_B_T = inputs

        self.offloader.wait_for_block(self.block_idx)
        x_B_T_H_W_D = self.block(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, rope_emb_L_1_1_D=rope_emb_L_1_1_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, rope_emb_L_1_1_D, adaln_lora_B_T_3D, timesteps_B_T)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, rope_emb_L_1_1_D, adaln_lora_B_T_3D, timesteps_B_T = inputs
        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        net_output_B_C_T_H_W = self.unpatchify(x_B_T_H_W_O)
        return net_output_B_C_T_H_W
