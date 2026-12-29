#!/usr/local/bin/python3

import sys

sys.path.append('./open_source_model/LLaVA-main')  # Replace it with your llava path
sys.path.append('./open_source_model/InstructBlip')  # Replace it with your instructblip path
sys.path.append('./open_source_model/mPLUG-Owl-main/mPLUG-Owl2')  # Replace it with your mplug-owl2 path

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import log
import json
import copy
import math
import re
import time
import torch
import numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
from corenlp_client import CoreNLP
from torch.utils.data import DataLoader
from transformers import StoppingCriteria, AutoTokenizer
from llava.model import *
from llava.conversation import conv_templates, SeparatorStyle
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
from functools import partial
import torch.nn.functional as F


def create_dir(name):
    if not os.path.exists(name):
        os.makedirs(name)


def bilinear_interpolation(img, height, width):
    """
	bilinear interpolation
	:param img: original image
	:param height: image height after scaling
	:param width: image width after scaling
	:return: image after scaling
	"""
    # height and width of original image
    ori_height, ori_width = img.shape[:2]
    # image after scaling
    dst = np.zeros((height, width, img.shape[2]))
    # scaling factor
    scale_x = float(ori_width) / width
    scale_y = float(ori_height) / height

    for i in range(height):
        for j in range(width):
            x = min(int(j * scale_x), ori_width - 2)
            y = min(int(i * scale_y), ori_height - 2)
            u = j * scale_x - x
            v = i * scale_y - y
            dst[i, j] = (1 - u) * (1 - v) * img[y, x] + \
                        u * (1 - v) * img[y, x + 1] + \
                        (1 - u) * v * img[y + 1, x] + \
                        u * v * img[y + 1, x + 1]
    return dst


def resize_and_crop_like_clip(image, target_size=224):
    """
    完全复制CLIPImageProcessor的方式：
    1. 调整最短边到target_size，保持长宽比
    2. 中心裁剪到target_size×target_size
    """
    from PIL import Image

    # 1. 调整最短边（保持长宽比）
    w, h = image.size

    # 计算缩放比例
    if w < h:  # 宽度是短边
        new_w = target_size
        new_h = int(h * (target_size / w))
    else:  # 高度是短边
        new_h = target_size
        new_w = int(w * (target_size / h))

    # 使用BICUBIC插值（与处理器一致）
    resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

    # 2. 中心裁剪
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    right = left + target_size
    bottom = top + target_size

    cropped = resized.crop((left, top, right, bottom))
    return cropped



def _project_attention_heads(concat_last, o_proj_weight, num_heads, head_dim):
    """Project each head with its own W_O column block: [B, Nh, H]."""
    if concat_last.ndim != 2 or concat_last.shape[-1] != num_heads * head_dim:
        raise ValueError("Invalid concatenated attention-head shape")
    if o_proj_weight.ndim != 2 or o_proj_weight.shape[1] != num_heads * head_dim:
        raise ValueError("Invalid o_proj.weight shape")
    heads = concat_last.float().reshape(concat_last.shape[0], num_heads, head_dim)
    blocks = o_proj_weight.detach().float().reshape(o_proj_weight.shape[0], num_heads, head_dim)
    # n is the head index, h is the output hidden coordinate. Do not index h as n.
    return torch.einsum('bnd,hnd->bnh', heads, blocks)


def _attention_gamma(down_weight, projected_heads):
    """Eq. (6)-(8), with down_weight [H,d] and projected_heads [Nh,H]."""
    weight = down_weight.float()
    heads = projected_heads.to(device=weight.device, dtype=torch.float32)
    if weight.ndim != 2 or heads.ndim != 2 or heads.shape[1] != weight.shape[0]:
        raise ValueError("FFN-column/head hidden dimensions do not match")
    if not torch.isfinite(weight).all() or not torch.isfinite(heads).all():
        raise ValueError("Non-finite attention-coupling input")
    norms = heads.norm(p=2, dim=1)
    total = norms.sum()
    if total.item() == 0:
        return torch.zeros(weight.shape[1], device=weight.device), torch.zeros_like(norms)
    alpha = norms / total
    denom = weight.norm(p=2, dim=0)[:, None] * norms[None, :]
    beta = (weight.T @ heads.T) / denom.clamp_min(torch.finfo(torch.float32).tiny)
    beta = torch.where(denom > 0, beta, torch.zeros_like(beta)).clamp(-1.0, 1.0)
    return (beta @ alpha).clamp(-1.0, 1.0), alpha


def _global_topk_mask(scores, top_k):
    """Eq. (10)-(11): exact global identities, positive scores, sum normalization."""
    if scores.ndim != 2 or not torch.isfinite(scores).all():
        raise ValueError("Expected a finite [layers, intermediate_size] score matrix")
    if not isinstance(top_k, int) or top_k <= 0 or top_k > scores.numel():
        raise ValueError("top_k must lie within the global neuron count")
    flat = scores.float().flatten()
    indices = torch.argsort(flat, descending=True, stable=True)[:top_k]
    selected = flat[indices]
    # The paper is ambiguous when TopK contains negatives. Refuse that case rather
    # than change the denominator or silently return fewer than K neurons.
    if not (selected > 0).all():
        raise ValueError(f"Only {int((flat > 0).sum())} positive scores; cannot form positive Top-{top_k}")
    coefficients = selected / selected.sum()
    mask = torch.zeros_like(flat)
    mask[indices] = coefficients
    return indices, mask.reshape_as(scores)


class trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.annotator = CoreNLP(
            url="http://localhost:9000",  # 默认端口
            timeout=30000,  # 超时时间
        )
        self.getModel()
        logger = log.get_logger(args.save_to + "/log")
        self.logger = logger
        logger.info(args)

    # Scoring hooks run on one teacher-forced prefix ending immediately before
    # the target noun's first subtoken. FFN and attention share that same forward.
    def _capture_head_inputs_llava(self, layer_idx, module, args, kwargs=None):
        if not args or args[0].ndim != 3 or args[0].shape[0] != 1:
            raise ValueError("AW-NeuSFT localization requires batch size 1")
        attn = self.model.model.layers[layer_idx].self_attn
        num_heads = getattr(attn, 'num_heads', self.model.config.num_attention_heads)
        head_dim = getattr(attn, 'head_dim', self.model.config.hidden_size // num_heads)
        projected = _project_attention_heads(args[0][:, -1, :], module.weight, num_heads, head_dim)
        for head_idx in range(num_heads):
            self.head_outputs[(layer_idx, head_idx)] = [projected[:, head_idx, :].detach().cpu()]

    def _capture_ffn_inputs_llava(self, layer_idx, module, args):
        if not args or args[0].ndim != 3 or args[0].shape[0] != 1:
            raise ValueError("Expected down_proj input [1,T,intermediate_size]")
        activation = args[0].detach()
        # This is SiLU(gate_proj(z)) * up_proj(z), not gate activation alone.
        self.ffn_inputs[layer_idx] = activation[0, -1, :].float().cpu()
        if getattr(self.args, 'cal_activations', False):
            image_tokens = activation.shape[1] - self._scoring_prefix_length + 1
            start = self._image_placeholder_position
            end = start + image_tokens
            if image_tokens <= 0 or end > activation.shape[1]:
                raise ValueError("Could not infer the expanded image-token interval")
            self.patch_activations[layer_idx] = activation[0, start:end, :].float().cpu()

    def compute_head_importance(self):
        alpha = {}
        for layer_idx, layer in enumerate(self.model.model.layers):
            count = getattr(layer.self_attn, 'num_heads', self.model.config.num_attention_heads)
            values = []
            for head_idx in range(count):
                snapshots = self.head_outputs.get((layer_idx, head_idx))
                if snapshots is None or len(snapshots) != 1 or snapshots[0].shape != (1, layer.mlp.down_proj.weight.shape[0]):
                    raise RuntimeError("Missing or invalid same-forward attention-head snapshot")
                values.append(snapshots[0][0].float().norm(p=2))
            norms = torch.stack(values)
            total = norms.sum()
            weights = norms / total if total.item() > 0 else torch.zeros_like(norms)
            for head_idx, value in enumerate(weights):
                alpha[(layer_idx, head_idx)] = value.item()
        return alpha

    def compute_attention_weighted_scores(self, raw_scores, alpha, head_dict, w_out_col, lam=1.0):
        """Compatibility API for Eq. (6)-(9); accepts a tensor or per-layer list."""
        if lam != 1.0:
            raise ValueError("The published Eq. (9) requires lam=1")
        final = raw_scores.float().clone()
        for layer_idx in range(raw_scores.shape[0]):
            keys = sorted(k for k in head_dict if k[0] == layer_idx)
            if not keys:
                raise RuntimeError(f"Missing attention heads at layer {layer_idx}")
            heads = torch.stack([head_dict[key][-1].reshape(-1).float() for key in keys])
            gamma, expected_alpha = _attention_gamma(w_out_col[layer_idx].T, heads)
            actual_alpha = torch.tensor([alpha[key] for key in keys])
            if not torch.allclose(actual_alpha, expected_alpha.cpu(), atol=1e-6, rtol=1e-5):
                raise ValueError("Head weights and head vectors come from different snapshots")
            final[layer_idx] = raw_scores[layer_idx].float() * (1.0 + gamma.to(final.device))
        if not torch.isfinite(final).all():
            raise ValueError("Non-finite neuron contribution score")
        return final

    def _noun_anchors(self, generated_ids):
        """Map noun character offsets to actual contextual generated token IDs."""
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
        tokenized = self.annotator.tokenize(text.replace('.', ' '))
        tagged = self.annotator.pos_tag(text.replace('.', ' '))
        words = [word for sentence in tokenized for word in sentence] if tokenized and isinstance(tokenized[0], (list, tuple)) else tokenized
        tags = [tag for sentence in tagged for tag in sentence] if tagged and isinstance(tagged[0], (list, tuple)) else tagged
        if len(words) != len(tags):
            raise RuntimeError("CoreNLP token and POS results are misaligned")
        nouns = sorted(set(word for word, pos in zip(words, tags) if pos.startswith('N')))
        prefixes = [self.tokenizer.decode(generated_ids[:i], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
                    for i in range(len(generated_ids) + 1)]
        if any(not text.startswith(prefix) for prefix in prefixes):
            raise RuntimeError("Tokenizer prefix decoding is not stable; noun alignment needs an explicit offset map")
        anchors = []
        for noun in nouns:
            match = re.search(r'(?<!\w)' + re.escape(noun) + r'(?!\w)', text, flags=re.IGNORECASE)
            if match is None:
                continue
            for pos in range(len(generated_ids)):
                if len(prefixes[pos]) <= match.start() < len(prefixes[pos + 1]):
                    anchors.append((noun, pos, int(generated_ids[pos])))
                    break
            else:
                raise RuntimeError(f"Cannot align first subtoken of noun {noun!r}")
        return text, anchors

    def _score_llava_noun(self, generated_ids, noun_position, target_token_id, image_tensor):
        if int(getattr(self.model.config, 'pretraining_tp', 1)) != 1:
            raise ValueError("Localization requires pretraining_tp=1 so o_proj/down_proj module hooks execute")
        self.head_outputs, self.ffn_inputs, self.patch_activations = {}, {}, {}
        suffix = torch.tensor(generated_ids[:noun_position], device=self.input_ids.device, dtype=self.input_ids.dtype)[None, :]
        prefix = torch.cat((self.input_ids, suffix), dim=1)
        self._scoring_prefix_length = prefix.shape[1]
        placeholders = (self.input_ids[0] == -200).nonzero(as_tuple=False).flatten().tolist()
        if len(placeholders) != 1:
            raise ValueError("This localization path requires exactly one LLaVA image placeholder")
        self._image_placeholder_position = placeholders[0]
        hooks = []
        try:
            for layer_idx, layer in enumerate(self.model.model.layers):
                hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(partial(self._capture_head_inputs_llava, layer_idx)))
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(partial(self._capture_ffn_inputs_llava, layer_idx)))
            with torch.no_grad():
                self.model(input_ids=prefix, images=image_tensor, use_cache=False, return_dict=True)
        finally:
            for hook in hooks:
                hook.remove()
        expected_layers = set(range(len(self.model.model.layers)))
        captured_layers = {layer for layer, _ in self.head_outputs}
        if set(self.ffn_inputs) != expected_layers or captured_layers != expected_layers:
            raise RuntimeError("Some o_proj/down_proj hooks were bypassed; check pretraining_tp and the model's attention/MLP implementation")
        scores, activations = [], []
        with torch.no_grad():
            output_weight = self.model.get_output_embeddings().weight
            for layer_idx, layer in enumerate(self.model.model.layers):
                weight = layer.mlp.down_proj.weight.detach().float()
                activation = self.ffn_inputs[layer_idx].to(weight.device)
                unembedding = output_weight[target_token_id].detach().to(device=weight.device, dtype=torch.float32)
                raw = (unembedding @ weight) * activation
                count = getattr(layer.self_attn, 'num_heads', self.model.config.num_attention_heads)
                heads = torch.stack([self.head_outputs[(layer_idx, h)][0][0] for h in range(count)])
                gamma, _ = _attention_gamma(weight, heads)
                score = raw * (1.0 + gamma)
                if not torch.isfinite(score).all():
                    raise ValueError(f"Non-finite score at layer {layer_idx}")
                scores.append(score.cpu())
                activations.append(activation.cpu())
        return torch.stack(scores), torch.stack(activations)

    # ===================== 每个名词单独保存 =====================
    def save_head_importance_for_noun(self, head_alpha, noun_dir):
        if not head_alpha:
            return
        importance_dir = f'{noun_dir}/head_importance'
        create_dir(importance_dir)

        importance_json = {}
        for (l, h), v in head_alpha.items():
            importance_json[f"layer_{l}_head_{h}"] = v

        with open(f'{importance_dir}/head_alpha.json', 'w', encoding='utf-8') as f:
            json.dump(importance_json, f, indent=2)

        if head_alpha:
            max_l = max(l for l, _ in head_alpha.keys()) + 1
            max_h = max(h for _, h in head_alpha.keys()) + 1
            mat = torch.zeros(max_l, max_h)
            for (l, h), v in head_alpha.items():
                mat[l, h] = v
            torch.save(mat, f'{importance_dir}/head_alpha_matrix.pt')

    def getModel(self):
        # Getting the required model
        if self.args.model_type == "llava":
            from llava.model.builder import load_pretrained_model
            from llava.conversation import conv_templates, SeparatorStyle
            from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
            from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, \
                DEFAULT_IM_END_TOKEN

            # load llava
            self.model_name = get_model_name_from_path(self.args.model_path)
            self.tokenizer, self.model, self.image_processor, context_len = load_pretrained_model(self.args.model_path,
                                                                                                  self.args.model_base,
                                                                                                  self.model_name)
            print('Successfully load.')

            # get query
            qs = self.args.query
            if self.model.config.mm_use_im_start_end:
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

            if 'llama-2' in self.model_name.lower():
                conv_mode = "llava_llama_2"
            elif "v1" in self.model_name.lower():
                conv_mode = "llava_v1"
            elif "mpt" in self.model_name.lower():
                conv_mode = "mpt"
            else:
                conv_mode = "llava_v0"

            if self.args.conv_mode is not None and conv_mode != self.args.conv_mode:
                print('[WARNING] the auto inferred conversation mode is {}, while `--conv-mode` is {}, using {}'.format(
                    conv_mode, self.args.conv_mode, self.args.conv_mode))
            else:
                self.args.conv_mode = conv_mode

            self.conv = conv_templates[self.args.conv_mode].copy()
            self.conv.append_message(self.conv.roles[0], qs)
            self.conv.append_message(self.conv.roles[1], None)
            prompt = self.conv.get_prompt()

            # add an instruction string for better generation
            if self.args.add_prompt:
                prompt += 'An image of'

            # get input ids
            self.input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX,
                                                   return_tensors='pt').unsqueeze(0).cuda()

            # image token length of llava is 256/441
            self.image_token_len = 256

            patch_cut = prompt[:prompt.find(DEFAULT_IMAGE_TOKEN)]
            self.patch_start = len(self.tokenizer.encode(patch_cut))
            self.patch_end = self.patch_start + self.image_token_len

        elif self.args.model_type == "instructblip":
            from modeling_instructblip import InstructBlipForConditionalGeneration
            from processing_instructblip import InstructBlipProcessor

            self.model = InstructBlipForConditionalGeneration.from_pretrained(self.args.model_path,
                                                                              low_cpu_mem_usage=True, device_map="auto")
            self.processor = InstructBlipProcessor.from_pretrained(self.args.model_path, low_cpu_mem_usage=True,
                                                                   device_map="auto")
            self.tokenizer = self.processor.tokenizer

            self.prompt = self.args.query
            if self.args.add_prompt:
                self.prompt += ' An image of'

            self.image_token_len = 32

        elif self.args.model_type == "mplug-owl2":
            from mplug_owl2.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
            from mplug_owl2.conversation import conv_templates, SeparatorStyle
            from mplug_owl2.model.builder import load_pretrained_model
            from mplug_owl2.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path, \
                KeywordsStoppingCriteria

            self.model_name = get_model_name_from_path(self.args.model_path)
            self.tokenizer, self.model, self.image_processor, context_len = load_pretrained_model(self.args.model_path,
                                                                                                  self.args.model_base,
                                                                                                  self.model_name)
            print('Successfully load.')

            inp = DEFAULT_IMAGE_TOKEN + self.args.query

            self.conv = conv_templates["mplug_owl2"].copy()
            self.conv.append_message(self.conv.roles[0], inp)
            self.conv.append_message(self.conv.roles[1], None)
            prompt = self.conv.get_prompt()

            # add an instruction string for better generation
            if self.args.add_prompt:
                prompt += ' An image of'

            print(prompt)

            # get input ids
            self.input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX,
                                                   return_tensors='pt').unsqueeze(0).cuda()

            self.image_token_len = 65

    def process_batch(self, batch):
        if "sbu" in self.args.task_type:
            image = Image.fromarray(np.uint8(batch['image'][0].numpy().transpose((1, 2, 0)) * 255))
            label = None
        else:
            raise NotImplementedError

        return image, label

    def perturbation(self, eval_data):
        test_dataloader = DataLoader(eval_data, batch_size=self.args.bz, num_workers=1, pin_memory=True)
        cnt = 0
        self.model.eval()

        for data in tqdm(test_dataloader):
            cnt += 1
            if cnt < self.args.start:
                continue

            print(f'cnt: {cnt}')

            noun_paths = glob(f'{self.args.save_to}/{cnt}/noun_*')

            with open(f'{noun_paths[0]}/data.json') as f:
                original_outputs = json.load(f)['caption']

            image, _ = self.process_batch(data)

            image_tensor = self.image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

            stop_str = self.conv.sep if self.conv.sep_style != SeparatorStyle.TWO else self.conv.sep2
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, self.input_ids)

            # randomly select neurons
            _random = torch.randperm(self.model.config.intermediate_size * self.model.config.num_hidden_layers)[
                      :self.args.top_neurons]
            random_mm_neurons = [[x // self.model.config.intermediate_size, x % self.model.config.intermediate_size] for
                                 x in _random]

            # modify model state dict
            state_dict = self.model.state_dict()
            original_w = []

            for i, mm_neuron in enumerate(random_mm_neurons):
                w = state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'].T
                original_w.append(copy.deepcopy(w[mm_neuron[1]]))
                w[mm_neuron[1]] += torch.randn(w.shape[1]).to(w.device) * self.args.sigma
                state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'] = w.T

            self.model.load_state_dict(state_dict)

            with torch.no_grad():
                output_ids = self.model.generate(
                    self.input_ids,
                    images=image_tensor.unsqueeze(0).half().cuda(),
                    max_new_tokens=50,
                    stopping_criteria=[stopping_criteria])

            input_token_len = self.input_ids.shape[1]
            print(output_ids[:, input_token_len:])
            n_diff_input_output = (self.input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
            outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            random_outputs = outputs.strip()

            print(f'random outputs: {random_outputs}')

            # reset model state dict
            for i, mm_neuron in enumerate(random_mm_neurons):
                w = state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'].T
                w[mm_neuron[1]] = original_w[i]
                state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'] = w.T

            self.model.load_state_dict(state_dict)

            for noun_path in noun_paths:
                print(f'noun: {noun_path.split("_")[-1]}')

                mm_neurons = torch.load(f'{noun_path}/mm_neurons')[:self.args.top_neurons]

                # modify model state dict
                state_dict = self.model.state_dict()
                original_w = []

                for i, mm_neuron in enumerate(mm_neurons):
                    w = state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'].T
                    original_w.append(copy.deepcopy(w[mm_neuron[1]]))
                    w[mm_neuron[1]] += torch.randn(w.shape[1]).to(w.device) * self.args.sigma
                    state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'] = w.T

                self.model.load_state_dict(state_dict)

                with torch.no_grad():
                    output_ids = self.model.generate(
                        self.input_ids,
                        images=image_tensor.unsqueeze(0).half().cuda(),
                        max_new_tokens=50,
                        stopping_criteria=[stopping_criteria])

                input_token_len = self.input_ids.shape[1]
                print(output_ids[:, input_token_len:])
                n_diff_input_output = (self.input_ids != output_ids[:, :input_token_len]).sum().item()
                if n_diff_input_output > 0:
                    print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
                outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
                outputs = outputs.strip()
                if outputs.endswith(stop_str):
                    outputs = outputs[:-len(stop_str)]
                outputs = outputs.strip()

                print(f'original outputs: {original_outputs}')
                print(f'perturb outputs: {outputs}')

                results = {'original outputs': original_outputs, 'perturb outputs': outputs,
                           'random outputs': random_outputs}

                with open(f'{noun_path}/perturb.json', 'w+', encoding='utf-8') as f:
                    f.write(json.dumps(results, indent=4, ensure_ascii=False))

                # reset model state dict
                for i, mm_neuron in enumerate(mm_neurons):
                    w = state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'].T
                    w[mm_neuron[1]] = original_w[i]
                    state_dict[f'model.layers.{mm_neuron[0]}.mlp.down_proj.weight'] = w.T

                self.model.load_state_dict(state_dict)

            if 0 < self.args.max_num <= cnt - self.args.start + 1 or self.args.end <= cnt:
                break

    def find_mm_neurons(self, eval_data):
        """Paper Eq. (5)-(11), using a single representative image per mask.

        Each noun directory is one independent localization result. Do not merge
        different images/nouns to build a category mask; choose a representative
        correctly answered image and that category's target noun directory.
        """
        if self.args.model_type != 'llava':
            raise NotImplementedError("The published attention-coupled path is implemented for LLaVA only")
        if int(self.args.bz) != 1:
            raise ValueError("AW-NeuSFT neuron localization requires --bz 1")
        test_dataloader = DataLoader(eval_data, batch_size=1, num_workers=1, pin_memory=True)
        self.model.eval()
        token_file = os.path.join(self.args.preparation_path, 'llava_13b_neuron_tokens')
        total_top_words = torch.load(token_file, map_location='cpu') if os.path.isfile(token_file) else None
        start_time, processed = time.perf_counter(), 0
        for cnt, data in enumerate(tqdm(test_dataloader), start=1):
            if cnt < self.args.start:
                continue
            sample_dir = f'{self.args.save_to}/{cnt}'
            create_dir(sample_dir)
            image, _ = self.process_batch(data)
            image.save(f'{sample_dir}/original_image.png')
            pixels = self.image_processor.preprocess(image, return_tensors='pt')['pixel_values']
            device = self.model.get_input_embeddings().weight.device
            dtype = self.model.dtype if self.model.dtype.is_floating_point else torch.float16
            pixels = pixels.to(device=device, dtype=dtype)
            display = resize_and_crop_like_clip(image, 224)
            img_tensor = torch.from_numpy(np.asarray(display).copy())
            stop_str = self.conv.sep if self.conv.sep_style != SeparatorStyle.TWO else self.conv.sep2
            stopping = KeywordsStoppingCriteria([stop_str], self.tokenizer, self.input_ids)
            if getattr(self.args, 'shuffle', False):
                raise ValueError("Image-token shuffling is an intervention and is disabled for paper neuron localization")
            with torch.no_grad():
                generated = self.model.generate(
                    self.input_ids, images=pixels, max_new_tokens=50, do_sample=False,
                    num_beams=1, stopping_criteria=[stopping],
                    return_dict_in_generate=True, output_scores=True)
            if not hasattr(generated, 'scores') or not hasattr(generated, 'sequences'):
                raise RuntimeError("LLaVA generate must support return_dict_in_generate and output_scores")
            new_count = len(generated.scores)
            if new_count == 0:
                raise RuntimeError("The model generated no answer tokens")
            # Works for both legacy (prompt+answer) and newer (answer-only) LLaVA.
            generated_ids = generated.sequences[0, -new_count:].detach().cpu().tolist()
            outputs, anchors = self._noun_anchors(generated_ids)
            caption = outputs.strip()
            if stop_str and caption.endswith(stop_str):
                caption = caption[:-len(stop_str)].strip()
            with open(f'{sample_dir}/outputs.txt', 'w', encoding='utf-8') as handle:
                handle.write(caption)
            with open(f'{sample_dir}/nouns.json', 'w', encoding='utf-8') as handle:
                json.dump([noun for noun, _, _ in anchors], handle, ensure_ascii=False)
            noun_activations = []
            for noun, noun_position, token_id in anchors:
                save_dir = f'{sample_dir}/noun_{noun}'
                create_dir(save_dir)
                scores, activation = self._score_llava_noun(generated_ids, noun_position, token_id, pixels)
                noun_activations.append(activation)
                # Validate the actual requested K before writing a usable mask.
                requested_k = int(getattr(self.args, 'top_neurons', 300))
                _global_topk_mask(scores, requested_k)
                indices = torch.argsort(scores.flatten(), descending=True, stable=True)
                indices = indices[scores.flatten()[indices] > 0][:max(10000, requested_k)]
                mm_neurons = [[int(i) // scores.shape[1], int(i) % scores.shape[1]] for i in indices]
                head_alpha = self.compute_head_importance()
                self.save_head_importance_for_noun(head_alpha, save_dir)
                results = {'caption': caption, 'top_neurons': [],
                           'anchor': {'noun': noun, 'generated_position': noun_position,
                                      'target_token_id': token_id, 'prediction_prefix_excludes_target': True},
                           'scoring': 'Q=(lm_head[target]@down_proj)*SwiGLU; score=Q*(1+gamma)',
                           'mask_normalization': 'positive global TopK score / sum(TopK scores)'}
                for layer_idx, neuron_idx in mm_neurons[:10]:
                    record = {'neuron': [layer_idx, neuron_idx], 'score': scores[layer_idx, neuron_idx].item()}
                    if total_top_words is not None:
                        record['tokens'] = total_top_words[layer_idx][neuron_idx][:10]
                    results['top_neurons'].append(record)
                with open(f'{save_dir}/data.json', 'w', encoding='utf-8') as handle:
                    json.dump(results, handle, ensure_ascii=False, indent=2)
                torch.save(mm_neurons, f'{save_dir}/mm_neurons')
                torch.save(scores, f'{save_dir}/attention_weighted_scores.pt')
                torch.save(activation, f'{save_dir}/anchor_ffn_activation.pt')
                counts = sorted(set([100, 200, 300, 400, 500, 800, 1000, requested_k]))
                self.save_neuron_positions(mm_neurons, scores, save_dir, noun)
                self.save_neuron_contribution_scores(scores, mm_neurons, save_dir, noun, counts)
                torch.save(img_tensor, f'{save_dir}/image_tensor')
                display.save(f'{save_dir}/image.png')
                if getattr(self.args, 'cal_activations', False):
                    self._save_llava_heatmaps(mm_neurons, img_tensor, save_dir)
            if noun_activations:
                torch.save(torch.stack(noun_activations), f'{sample_dir}/last_activation')
            processed += 1
            if (0 < self.args.max_num <= cnt - self.args.start + 1) or self.args.end <= cnt:
                break
        print(f"avg time: {(time.perf_counter() - start_time) / max(processed, 1)}")

    def _save_llava_heatmaps(self, mm_neurons, img_tensor, save_dir):
        """Visualization only; never used to derive scores or training masks."""
        base = Image.fromarray(np.uint8(img_tensor.numpy())).convert('RGBA')
        def save_map(values, heat_path, mask_path):
            count = values.numel()
            side = math.isqrt(count)
            if side * side != count:
                raise ValueError(f"Expected a square image patch grid, got {count} tokens")
            grid = values.reshape(side, side).numpy()
            resized = cv2.resize(grid, (base.width, base.height), interpolation=cv2.INTER_LINEAR)
            scale = float(resized.max() - resized.min())
            normalized = (resized - resized.min()) / scale if scale > 0 else np.zeros_like(resized)
            heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * normalized), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            overlay = Image.fromarray(heat).convert('RGBA')
            overlay.putalpha(127)
            Image.alpha_composite(base, overlay).convert('RGB').save(heat_path)
            alpha = np.where(resized > np.percentile(resized, 95), 0, 200).astype(np.uint8)
            shade = np.zeros((base.height, base.width, 4), dtype=np.uint8)
            shade[:, :, 3] = alpha
            Image.alpha_composite(base, Image.fromarray(shade, 'RGBA')).convert('RGB').save(mask_path)
        for number in [1, 10, 50, 100, 500, 1000]:
            selected = mm_neurons[:number]
            values = torch.stack([self.patch_activations[layer][:, neuron] for layer, neuron in selected]).mean(dim=0)
            save_map(values, f'{save_dir}/heatmap_average_{number}.png', f'{save_dir}/mask_average_{number}.png')
        for layer, neuron in mm_neurons[:5]:
            values = self.patch_activations[layer][:, neuron]
            torch.save(values, f'{save_dir}/activation_L{layer}_u{neuron}')
            save_map(values, f'{save_dir}/heatmap_L{layer}_u{neuron}.png', f'{save_dir}/mask_L{layer}_u{neuron}.png')

    def save_neuron_positions(self, mm_neurons, scores, save_dir, noun_name=""):
        """
        保存前100和前500个神经元的位置到txt文件
        mm_neurons: 神经元列表，格式为[[layer1, neuron1], [layer2, neuron2], ...]
        scores: 得分矩阵，shape为[num_layers, num_neurons]
        save_dir: 保存目录
        noun_name: 可选，名词名称，用于文件名
        """
        counts_to_save = [100, 500, 200, 300, 400, 1000, 800]

        for count in counts_to_save:
            current_neurons = mm_neurons[:min(count, len(mm_neurons))]

            if noun_name:
                txt_file = f'{save_dir}/neurons_top{count}_{noun_name}.txt'
            else:
                txt_file = f'{save_dir}/neurons_top{count}.txt'

            print(f"\n保存前 {count} 个神经元位置到: {txt_file}")

            with open(txt_file, 'w', encoding='utf-8') as f:
                f.write(f"# 前 {count} 个多模态神经元位置\n")
                if noun_name:
                    f.write(f"# 名词: {noun_name}\n")
                f.write(f"# 格式: 排名 层号 神经元编号 得分\n")
                f.write("=" * 50 + "\n")

                for i, (layer_idx, neuron_idx) in enumerate(current_neurons):
                    neuron_score = scores[layer_idx][neuron_idx].item()
                    f.write(f"{layer_idx}_{neuron_idx}\n")

        print(f"神经元位置已保存到 {save_dir} 目录")
        return counts_to_save

    def save_neuron_contribution_scores(self, scores, mm_neurons, save_dir, noun_name="", top_k_list=None):
        """Write compatible position/weight TXT files using the paper's sum normalization."""
        score_dir = f"{save_dir}/contribution_scores"
        create_dir(score_dir)
        for top_k in (top_k_list or [int(getattr(self.args, 'top_neurons', 300))]):
            try:
                indices, mask = _global_topk_mask(scores, int(top_k))
            except ValueError as error:
                print(f"[AW-NeuSFT] Do not export Top-{top_k}: {error}")
                continue
            records = []
            txt_file = f"{score_dir}/top{top_k}_scores_{noun_name}.txt"
            with open(txt_file, 'w', encoding='utf-8') as handle:
                handle.write(f"# AW-NeuSFT Eq.(10)-(11); K={top_k}; normalization=sum; noun={noun_name}\n")
                handle.write("# layer_neuron\tsoft_update_coefficient; apply to AdamW update, not gradient\n")
                for index in indices.tolist():
                    layer, neuron = divmod(index, scores.shape[1])
                    coefficient = mask[layer, neuron].item()
                    handle.write(f"{layer}_{neuron}\t{coefficient:.17g}\n")
                    records.append({'layer': layer, 'neuron': neuron,
                                    'score': scores[layer, neuron].item(), 'coefficient': coefficient})
            with open(f'{txt_file}.json', 'w', encoding='utf-8') as handle:
                json.dump({'format': 'aw_neusft_mask_v1', 'normalization': 'sum',
                           'top_k': int(top_k), 'noun': noun_name,
                           'shape': list(scores.shape), 'neurons': records}, handle, ensure_ascii=False, indent=2)
            print(f"Top-{top_k} normalized update coefficients saved: {txt_file}")
        return score_dir

    def _algorithm1_knowledge_editing_with_real_activations(self, state_dict, mm_neurons, W_u,
                                                             source_token_id, target_token_id,
                                                             source_noun_path, image_tensor, stop_str, stopping_criteria):
        """
        使用真实激活值的论文算法1实现
        """
        beta = 4.0

        v_0 = W_u[source_token_id].clone()
        v_1 = W_u[target_token_id].clone()

        sample_dir = os.path.dirname(source_noun_path)
        last_activation_path = os.path.join(sample_dir, 'last_activation')
        if os.path.exists(last_activation_path):
            try:
                last_activation = torch.load(last_activation_path)
                print(f"成功加载全局激活数据: {last_activation.shape}")
            except Exception as e:
                last_activation = None
                print(f"加载全局激活数据失败: {e}")
        else:
            last_activation = None
            print("没找到last_activation")

        state_dict = self.model.state_dict()
        original_w = []
        for neuron_idx, (layer_idx, neuron_pos) in enumerate(mm_neurons):
            print(f"\n处理神经元 {neuron_idx + 1}/{len(mm_neurons)}: L{layer_idx}.U{neuron_pos}")

            w_key = f'model.layers.{layer_idx}.mlp.down_proj.weight'
            w_tensor = state_dict[w_key]

            print(f"  权重矩阵原始形状: {w_tensor.shape}")
            print(f"  神经元位置: {neuron_pos}")
            if neuron_pos >= w_tensor.shape[1]:
                print(f"  错误: 神经元位置 {neuron_pos} 超出范围 (最大: {w_tensor.shape[1] - 1})")
                continue
            w = w_tensor.T.clone()
            print(f"  转置后形状: {w.shape}")

            o_i_l = 1.0

            if last_activation is not None:
                try:
                    noun_name = os.path.basename(source_noun_path).split('_')[1]

                    base_dir = os.path.dirname(source_noun_path)
                    cnt_dir = os.path.dirname(base_dir) if 'noun_' in base_dir else base_dir
                    nouns_json_path = os.path.join(cnt_dir, 'nouns.json')

                    if os.path.exists(nouns_json_path):
                        with open(nouns_json_path, 'r', encoding='utf-8') as f:
                            nouns_list = json.load(f)

                        if noun_name in nouns_list:
                            noun_index = nouns_list.index(noun_name)

                            if (noun_index < last_activation.shape[0] and
                                    layer_idx < last_activation.shape[1] and
                                    neuron_pos < last_activation.shape[2]):
                                o_i_l = last_activation[noun_index, layer_idx, neuron_pos].item()
                                print(f"  从last_activation加载激活值: {o_i_l:.6f} (名词: {noun_name}, 索引: {noun_index})")
                            else:
                                print(f"  索引超出范围: noun={noun_index}, layer={layer_idx}, neuron={neuron_pos}")
                                print(f"  last_activation形状: {last_activation.shape}")
                        else:
                            print(f"  名词 '{noun_name}' 不在nouns.json中")
                    else:
                        print(f"  未找到nouns.json: {nouns_json_path}")

                except Exception as e:
                    print(f"  从last_activation提取失败: {e}")

            delta_w = (o_i_l / (2 * beta)) * (v_1 - v_0)

            w_current = w[neuron_pos]
            original_w.append(copy.deepcopy(w_current))
            w_updated = w_current + delta_w.to(w_current.device)
            w[neuron_pos] = w_updated
            state_dict[w_key] = w.T

            original_dot_v0 = torch.dot(w_current, v_0).item()
            original_dot_v1 = torch.dot(w_current, v_1).item()
            updated_dot_v0 = torch.dot(w_updated, v_0).item()
            updated_dot_v1 = torch.dot(w_updated, v_1).item()

            print(f"  激活值 o_i^l = {o_i_l:.6f}")
            print(f"  原始: w·v_0={original_dot_v0:.6f}, w·v_1={original_dot_v1:.6f}")
            print(f"  更新后: w·v_0={updated_dot_v0:.6f}, w·v_1={updated_dot_v1:.6f}")
            print(f"  改进: (w·v_1 - w·v_0)从 {(original_dot_v1 - original_dot_v0):.6f} 变为 {(updated_dot_v1 - updated_dot_v0):.6f}")
            print(f"  Δw范数: {delta_w.norm().item():.6f}")

        self.model.load_state_dict(state_dict)
        with torch.no_grad():
            output_ids = self.model.generate(
                self.input_ids,
                images=image_tensor.unsqueeze(0).half().cuda(),
                max_new_tokens=50,
                stopping_criteria=[stopping_criteria])

        input_token_len = self.input_ids.shape[1]
        print(output_ids[:, input_token_len:])
        n_diff_input_output = (self.input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        edited_output = outputs.strip()

        print(f'edit_output: {edited_output}')

        for neuron_idx, (layer_idx, neuron_pos) in enumerate(mm_neurons):
            print(f"\n恢复神经元 {neuron_idx + 1}/{len(mm_neurons)}: L{layer_idx}.U{neuron_pos}")
            w_key = f'model.layers.{layer_idx}.mlp.down_proj.weight'
            w_tensor = state_dict[w_key]
            w = w_tensor.T.clone()
            if neuron_pos >= w.shape[0]:
                print(f"  警告: 神经元位置 {neuron_pos} 超出范围，跳过恢复")
                continue

            if neuron_idx < len(original_w):
                w[neuron_pos] = original_w[neuron_idx]
                state_dict[w_key] = w.T
            else:
                print(f"  警告: 没有找到神经元 {neuron_idx} 的原始权重")

        self.model.load_state_dict(state_dict)

        with torch.no_grad():
            output_ids = self.model.generate(
                self.input_ids,
                images=image_tensor.unsqueeze(0).half().cuda(),
                max_new_tokens=50,
                stopping_criteria=[stopping_criteria])

        input_token_len = self.input_ids.shape[1]
        print(output_ids[:, input_token_len:])
        n_diff_input_output = (self.input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        original_output = outputs.strip()

        print(f'orignal outputs: {original_output}')
        return original_output, edited_output

    def knowledge_editing_with_real_activations(self, eval_data, source_concept, target_concept):
        """
        使用真实激活值的知识编辑
        """
        test_dataloader = DataLoader(eval_data, batch_size=self.args.bz, num_workers=1, pin_memory=True)
        cnt = 0

        source_token_id = self.tokenizer.encode(source_concept, add_special_tokens=False)
        target_token_id = self.tokenizer.encode(target_concept, add_special_tokens=False)

        if not source_token_id or not target_token_id:
            print(f"无法编码概念")
            return

        source_token_id = source_token_id[0]
        target_token_id = target_token_id[0]

        print(f"使用真实激活值的知识编辑")
        print(f"源概念: {source_concept} (token_id: {source_token_id})")
        print(f"目标概念: {target_concept} (token_id: {target_token_id})")

        for data in tqdm(test_dataloader):
            cnt += 1
            if cnt < self.args.start:
                continue

            print(f"\n处理样本 {cnt}")

            noun_paths = glob(f'{self.args.save_to}/{cnt}/noun_*')
            source_path = None
            for path in noun_paths:
                if path.split("_")[-1] == source_concept:
                    source_path = path
                    break

            if not source_path:
                print(f"  未找到概念 {source_concept} 的数据")
                continue

            print(f"  找到路径: {source_path}")

            activation_files = glob(f'{source_path}/activation_L*_u*')
            print(f"  找到 {len(activation_files)} 个激活文件")

            try:
                mm_neurons = torch.load(f'{source_path}/mm_neurons')
                print(f"  加载 {len(mm_neurons)} 个神经元")
            except Exception as e:
                print(f"  加载神经元失败: {e}")
                continue

            top_k = min(self.args.top_neurons, len(mm_neurons))
            mm_neurons = mm_neurons[:top_k]

            image, _ = self.process_batch(data)
            image_tensor = self.image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

            stop_str = self.conv.sep if self.conv.sep_style != SeparatorStyle.TWO else self.conv.sep2
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, self.input_ids)

            state_dict = self.model.state_dict()

            W_u = None
            for key in ['lm_head.weight', 'language_model.lm_head.weight']:
                if key in state_dict:
                    W_u = state_dict[key]
                    print(f"\嵌入矩阵形状 {W_u.shape}")
                    break

            if W_u is None:
                print("  错误: 未找到嵌入矩阵")
                continue

            original_output, edited_output = self._algorithm1_knowledge_editing_with_real_activations(
                state_dict, mm_neurons, W_u,
                source_token_id, target_token_id,
                source_path, image_tensor, stop_str, stopping_criteria
            )

            results = {
                'sample_id': cnt,
                'source_concept': source_concept,
                'target_concept': target_concept,
                'original_output': original_output,
                'edited_output': edited_output,
                'neurons_used': len(mm_neurons),
                'activation_files_found': len(activation_files)
            }

            result_dir = f'{self.args.save_to}/{cnt}/real_activation_editing'
            create_dir(result_dir)

            result_file = f'{result_dir}/{source_concept}_to_{target_concept}.json'
            with open(result_file, 'w+', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            print(f"  原始输出: {original_output}")
            print(f"  编辑后输出: {edited_output}")
            print(f"  结果保存到: {result_file}")

            if 0 < self.args.max_num <= cnt - self.args.start + 1 or self.args.end <= cnt:
                break
