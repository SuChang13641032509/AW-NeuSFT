# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import copy
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence, List

import torch

import transformers
import tokenizers

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from torch.utils.data import Dataset
from llava.train.llava_trainer import LLaVATrainer

from llava import conversation as conversation_lib
from llava.model import *
from llava.mm_utils import tokenizer_image_token

from PIL import Image


local_rank = None


def rank0_print(*args):
    if local_rank in (None, -1, 0):
        print(*args)


from packaging import version
IS_TOKENIZER_GREATER_THAN_0_14 = version.parse(tokenizers.__version__) >= version.parse('0.14')


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=True)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)   # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default='flat')
    mm_vision_select_feature: Optional[str] = field(default="patch")
    # 新增：按灾害类型配置神经元文件
    neuron_fire_file: Optional[str] = field(default=None)
    neuron_flood_file: Optional[str] = field(default=None)
    neuron_landslide_file: Optional[str] = field(default=None)
    neuron_volcano_file: Optional[str] = field(default=None)


@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: str = 'square'


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler']
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # Only save Adapter
        keys_to_match = ['mm_projector']
        if getattr(trainer.args, "use_im_start_end", False):
            keys_to_match.extend(['embed_tokens', 'embed_in'])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
        trainer.model.config.save_pretrained(output_dir)

        current_folder = output_dir.split('/')[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith('checkpoint-'):
                mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(weight_to_save, os.path.join(mm_projector_folder, f'{current_folder}.bin'))
            else:
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx+2:cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = 'unknown'
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def preprocess_multimodal(
    sources: Sequence[str],
    data_args: DataArguments
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_IMAGE_TOKEN in sentence['value']:
                sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '').strip()
                sentence['value'] = DEFAULT_IMAGE_TOKEN + '\n' + sentence['value']
                sentence['value'] = sentence['value'].strip()
                if "mmtag" in conversation_lib.default_conversation.version:
                    sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '<Image>' + DEFAULT_IMAGE_TOKEN + '</Image>')
            replace_token = DEFAULT_IMAGE_TOKEN
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources


def preprocess_llama_2(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_2

    # Mask targets
    sep = "[/INST] "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_v1(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            if i != 0 and not tokenizer.legacy and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len -= 1
                instruction_len -= 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_mpt(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.MPT

    # Mask targets
    sep = conv.sep + conv.roles[1]
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])] # system + user + gpt
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx+2]))    # user + gpt
        cur_len = 0
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 1
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 1

            if i != 0 and getattr(tokenizer, 'legacy', False) and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len += 1
                instruction_len += 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_plain(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        assert len(source) == 2
        assert DEFAULT_IMAGE_TOKEN in source[0]['value']
        source[0]['value'] = DEFAULT_IMAGE_TOKEN
        conversation = source[0]['value'] + source[1]['value'] + conversation_lib.default_conversation.sep
        conversations.append(conversation)
    # tokenize conversations
    input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        tokenized_len = len(tokenizer_image_token(source[0]['value'], tokenizer))
        target[:tokenized_len] = IGNORE_INDEX

    return dict(input_ids=input_ids, labels=targets)


def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.PLAIN:
        return preprocess_plain(sources, tokenizer)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.LLAMA_2:
        return preprocess_llama_2(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version.startswith("v1"):
        return preprocess_v1(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version == "mpt":
        return preprocess_mpt(sources, tokenizer, has_image=has_image)
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)
    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_image_token(prompt, tokenizer)) for prompt in prompts]

    if has_image:
        input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_image:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source], tokenizer)["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str,
                 tokenizer: transformers.PreTrainedTokenizer,
                 data_args: DataArguments):
        super(LazySupervisedDataset, self).__init__()
        with open(data_path, "r", encoding="utf-8") as stream:
            list_data_dict = json.load(stream)

        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if 'image' in sample else 0
            length_list.append(sum(len(conv['value'].split()) for conv in sample['conversations']) + img_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv['value'].split()) for conv in sample['conversations'])
            cur_len = cur_len if 'image' in sample else -cur_len
            length_list.append(cur_len)
        return length_list

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        # 新增：读取灾害类型
        disaster_type = sources.get("disaster_type", "unknown")

        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
        if 'image' in sources[0]:
            image_file = self.list_data_dict[i]['image']
            image_folder = self.data_args.image_folder
            processor = self.data_args.image_processor
            image = Image.open(os.path.join(image_folder, image_file)).convert('RGB')
            if self.data_args.image_aspect_ratio == 'pad':
                def expand2square(pil_img, background_color):
                    width, height = pil_img.size
                    if width == height:
                        return pil_img
                    elif width > height:
                        result = Image.new(pil_img.mode, (width, width), background_color)
                        result.paste(pil_img, (0, (width - height) // 2))
                        return result
                    else:
                        result = Image.new(pil_img.mode, (height, height), background_color)
                        result.paste(pil_img, ((height - width) // 2, 0))
                        return result
                image = expand2square(image, tuple(int(x*255) for x in processor.image_mean))
                image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            else:
                image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            sources = preprocess_multimodal(
                copy.deepcopy([e["conversations"] for e in sources]),
                self.data_args)
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])
        data_dict = preprocess(
            sources,
            self.tokenizer,
            has_image=('image' in self.list_data_dict[i]))
        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0],
                             labels=data_dict["labels"][0])

        # image exist in the data
        if 'image' in self.list_data_dict[i]:
            data_dict['image'] = image
            # 新增：把灾害类型传入batch
            data_dict['disaster_type'] = disaster_type
        elif self.data_args.is_multimodal:
            # image does not exist in the data, but the model is multimodal
            crop_size = self.data_args.image_processor.crop_size
            data_dict['image'] = torch.zeros(3, crop_size['height'], crop_size['width'])
            data_dict['disaster_type'] = disaster_type
        data_dict["disaster_type"] = disaster_type
        return data_dict


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                 batch_first=True,
                                                 padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, :self.tokenizer.model_max_length]
        labels = labels[:, :self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        if 'image' in instances[0]:
            images = [instance['image'] for instance in instances]
            if all(x is not None and x.shape == images[0].shape for x in images):
                batch['images'] = torch.stack(images)
            else:
                batch['images'] = images

        # 新增：传递灾害类型
        if 'disaster_type' in instances[0]:
            batch['disaster_types'] = [inst['disaster_type'] for inst in instances]

        return batch


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer,
                                data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedDataset(tokenizer=tokenizer,
                                data_path=data_args.data_path,
                                data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def canonical_disaster_type(value):
    """One fixed localization mask per disaster category."""
    value = str(value).strip().lower()
    aliases = {"wildfire": "fire", "wildfires": "fire", "fires": "fire",
               "floods": "flood", "landslides": "landslide", "volcanoes": "volcano"}
    return aliases.get(value, value)


def load_neurons_simple(file_path):
    """Read a global-TopK file: ``layer_neuron positive_score`` per line.

    Scores may already be normalized.  They are normalized again across ALL
    listed layers by build_neuron_weights, never independently within a layer.
    """
    import math
    if file_path is None or str(file_path).strip() == "":
        return []
    if not os.path.isfile(file_path):
        raise FileNotFoundError("Neuron score file does not exist: " + str(file_path))
    result, seen = [], set()
    with open(file_path, "r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            try:
                position = parts[0].replace(",", "_").split("_")
                if len(parts) < 2 or len(position) != 2:
                    raise ValueError("expected layer_neuron score")
                layer, column = map(int, position)
                score = float(parts[1])
                if layer < 0 or column < 0 or not math.isfinite(score) or score <= 0:
                    raise ValueError("indices must be nonnegative and score finite and positive")
                if (layer, column) in seen:
                    raise ValueError("duplicate neuron identity")
            except (ValueError, IndexError) as error:
                raise ValueError("Invalid neuron at %s:%d: %s" %
                                 (file_path, line_number, error)) from error
            seen.add((layer, column))
            result.append((layer, column, score))
    if not result:
        raise ValueError("Neuron score file is empty: " + str(file_path))
    return result


def build_neuron_weights(model, neuron_list):
    """Eq. (10)-(11): global positive-score normalization, down_proj COLUMNS."""
    import math
    import re
    if not neuron_list:
        return {}
    by_layer = {}
    for name, parameter in model.named_parameters():
        match = re.search(r'(?:^|\.)layers\.(\d+)\.mlp\.down_proj\.weight$', name)
        if match:
            layer = int(match.group(1))
            if layer in by_layer:
                raise ValueError("Ambiguous down_proj layer %d" % layer)
            if parameter.ndim != 2 or hasattr(parameter, "ds_id"):
                raise ValueError("AW-NeuSFT requires unsharded 2D down_proj parameters")
            by_layer[layer] = (name, parameter)
    if not by_layer:
        raise ValueError("No Llama-style layers.*.mlp.down_proj.weight found")
    total = math.fsum(float(score) for _, _, score in neuron_list)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("The global selected score sum must be finite and positive")
    weights, seen = {}, set()
    for layer, column, score in neuron_list:
        if (layer, column) in seen:
            raise ValueError("Duplicate selected neuron: %s" % ((layer, column),))
        seen.add((layer, column))
        if layer not in by_layer:
            raise ValueError("Selected layer %d is absent from the model" % layer)
        name, parameter = by_layer[layer]
        if not 0 <= column < parameter.shape[1] or not math.isfinite(score) or score <= 0:
            raise ValueError("Invalid selected column/score: %s" % ((layer, column, score),))
        if name not in weights:
            weights[name] = torch.zeros(parameter.shape[1], dtype=torch.float64)
        weights[name][column] = float(score) / total
    return weights


class SparseColumnMaskedAdamW(torch.optim.Optimizer):
    """AdamW with exact freezing and Eq. (12) on a sparse union of FFN columns.

    A Parameter retains its original identity/shape.  State is stored only for
    columns appearing in at least one category mask.  Every such column has its
    OWN integer step count; inactive columns' moments, steps and master weights
    are never assigned to.  Soft weights scale the COMPLETE AdamW delta, not g.

    FP16/BF16 model weights use FP32 master weights.  The public model therefore
    receives rounded selected weights; tiny selected updates accumulate in the
    master until representable.  Unselected public weights remain bitwise equal.
    """
    def __init__(self, groups, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        if lr < 0 or eps < 0 or weight_decay < 0:
            raise ValueError("Invalid AdamW learning rate, epsilon or weight decay")
        if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("Invalid AdamW betas")
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.active_category = None
        self._active = {}
        self._parameter_groups = {}
        for group in self.param_groups:
            if len(group["params"]) != 1:
                raise ValueError("Each masked optimizer group must contain one down_proj")
            parameter = group["params"][0]
            columns = group["column_ids"]
            if parameter.ndim != 2 or sorted(set(columns)) != columns or not columns:
                raise ValueError("Expected sorted unique down_proj column IDs")
            if columns[-1] >= parameter.shape[1] or columns[0] < 0:
                raise ValueError("Masked optimizer column is out of bounds")
            for category_weights in group["class_weights"].values():
                if len(category_weights) != len(columns):
                    raise ValueError("Mask width does not match the union of columns")
                if any(not 0 <= float(value) <= 1 for value in category_weights):
                    raise ValueError("Normalized mask values must lie in [0, 1]")
            self._parameter_groups[parameter] = group
            state_dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
            ids = torch.tensor(columns, device=parameter.device, dtype=torch.long)
            master = parameter.detach().index_select(1, ids).to(dtype=state_dtype).clone()
            self.state[parameter] = {
                "master": master,
                "exp_avg": torch.zeros_like(master),
                "exp_avg_sq": torch.zeros_like(master),
                "step": torch.zeros(len(columns), dtype=torch.int64, device=parameter.device),
            }

    def set_category(self, category):
        if not all(category in group["class_weights"] for group in self.param_groups):
            raise ValueError("No neuron mask configured for disaster category: " + str(category))
        self.active_category = category
        self._active = {}
        for group in self.param_groups:
            parameter = group["params"][0]
            weights = torch.tensor(group["class_weights"][category], device=parameter.device,
                                   dtype=self.state[parameter]["master"].dtype)
            positions = torch.nonzero(weights > 0, as_tuple=False).flatten()
            columns = torch.tensor(group["column_ids"], device=parameter.device,
                                   dtype=torch.long).index_select(0, positions)
            self._active[parameter] = (positions, columns, weights.index_select(0, positions))

    def hard_mask_gradient(self, parameter, gradient):
        """Exclude frozen coordinates from Trainer's gradient norm/clipping.

        This is ONLY a binary selection, never the soft update coefficient.
        Adam moments below receive the unweighted selected gradients.
        """
        if self.active_category is None:
            raise RuntimeError("Set a disaster category before backward")
        if gradient.is_sparse:
            raise RuntimeError("Sparse gradients are unsupported for down_proj")
        _, columns, _ = self._active[parameter]
        result = torch.zeros_like(gradient)
        if columns.numel():
            result.index_copy_(1, columns, gradient.index_select(1, columns))
        return result

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.active_category is None:
            raise RuntimeError("Set a disaster category before optimizer.step")
        for group in self.param_groups:
            parameter = group["params"][0]
            if parameter.grad is None:
                continue
            positions, columns, mask = self._active[parameter]
            if not positions.numel():
                continue
            if parameter.grad.is_sparse:
                raise RuntimeError("Sparse gradients are unsupported")
            state = self.state[parameter]
            gradient = parameter.grad.detach().index_select(1, columns).to(state["master"].dtype)
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Non-finite active gradient; no valid AdamW update")
            master = state["master"].index_select(1, positions)
            first = state["exp_avg"].index_select(1, positions)
            second = state["exp_avg_sq"].index_select(1, positions)
            steps = state["step"].index_select(0, positions) + 1
            beta1, beta2 = group["betas"]
            first.mul_(beta1).add_(gradient, alpha=1 - beta1)
            second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
            count = steps.to(dtype=master.dtype)
            correction1 = 1 - torch.pow(torch.full_like(count, beta1), count)
            correction2 = 1 - torch.pow(torch.full_like(count, beta2), count)
            denominator = second.sqrt() / correction2.sqrt().unsqueeze(0)
            denominator.add_(group["eps"])
            adaptive = (first / correction1.unsqueeze(0)) / denominator
            # Eq. (12). The mask scales BOTH Adam's adaptive update and decay.
            raw_delta = -group["lr"] * (adaptive + group["weight_decay"] * master)
            master.add_(mask.unsqueeze(0) * raw_delta)
            # Write ONLY active columns: zero-mask state and model coordinates
            # are not touched, even when they contain historical nonzero moments.
            state["master"].index_copy_(1, positions, master)
            state["exp_avg"].index_copy_(1, positions, first)
            state["exp_avg_sq"].index_copy_(1, positions, second)
            state["step"].index_copy_(0, positions, steps)
            parameter.index_copy_(1, columns, master.to(dtype=parameter.dtype))
        return loss

    def state_dict(self):
        result = super().state_dict()
        result["aw_masked_adamw_version"] = 1
        return result

    def load_state_dict(self, state_dict):
        """Preserve FP32 moments/master and integer per-column counts on resume."""
        if state_dict.get("aw_masked_adamw_version") != 1:
            raise ValueError("Cannot resume a legacy AdamW checkpoint as masked AdamW. "
                             "Use a new output_dir, or load model weights without optimizer state.")
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("The checkpoint's neuron union differs from this run")
        for saved, current in zip(saved_groups, self.param_groups):
            for key in ("name", "column_ids", "class_weights"):
                if saved.get(key) != current.get(key):
                    raise ValueError("Checkpoint mask/parameter mismatch: " + key)
        super().load_state_dict(state_dict)
        # torch Optimizer's default loader may cast state tensors to BF16/FP16
        # because the model Parameter has that dtype. Restore exact saved states.
        for saved, group in zip(saved_groups, self.param_groups):
            for saved_id, parameter in zip(saved["params"], group["params"]):
                original = state_dict["state"][saved_id]
                dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
                expected = (parameter.shape[0], len(group["column_ids"]))
                if any(tuple(original[key].shape) != expected
                       for key in ("master", "exp_avg", "exp_avg_sq")):
                    raise ValueError("Invalid sparse optimizer state shape")
                if tuple(original["step"].shape) != (expected[1],):
                    raise ValueError("Invalid per-column step shape")
                self.state[parameter] = {
                    key: original[key].detach().to(device=parameter.device,
                          dtype=torch.int64 if key == "step" else dtype).clone()
                    for key in ("master", "exp_avg", "exp_avg_sq", "step")
                }
        self._parameter_groups = {group["params"][0]: group for group in self.param_groups}
        self.active_category = None
        self._active = {}


class AWCategoryWindowSampler(torch.utils.data.Sampler):
    """Deterministic class-homogeneous GLOBAL optimizer windows.

    HF Accelerate shards the global batches across DDP ranks. Padding within a
    category makes each class block a multiple of world_size*batch*accumulation,
    so every microbatch in a step (and every rank) has the same category.  At
    most one incomplete optimizer window per category is padded by repetition.
    """
    def __init__(self, labels, batch_size, world_size, accumulation_steps):
        window = int(batch_size) * int(world_size) * int(accumulation_steps)
        if window < 1:
            raise ValueError("Invalid global optimizer batch size")
        grouped = {}
        for index, label in enumerate(labels):
            grouped.setdefault(canonical_disaster_type(label), []).append(index)
        self.indices, self.padding_count = [], 0
        for label, indices in grouped.items():
            padded_size = ((len(indices) + window - 1) // window) * window
            self.indices.extend(indices[index % len(indices)] for index in range(padded_size))
            self.padding_count += padded_size - len(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class _AWMaskWindowCallback(transformers.TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        # Runs even if AMP skipped the optimizer due to an overflow.
        self.trainer._aw_window_category = None
        return control


class AWNeuronTrainer(LLaVATrainer):
    """HF/LLaVA integration; applies masks INSIDE the actual optimizer step."""
    def __init__(self, *args, neuron_masks=None, **kwargs):
        self.neuron_masks = neuron_masks or {}
        self._aw_window_category = None
        self._aw_optimizer = None
        self._aw_gradient_hooks = []
        super().__init__(*args, **kwargs)
        self.add_callback(_AWMaskWindowCallback(self))

    def _get_train_sampler(self):
        if self.train_dataset is None:
            return None
        labels = [sample.get("disaster_type", "unknown")
                  for sample in self.train_dataset.list_data_dict]
        sampler = AWCategoryWindowSampler(
            labels, getattr(self, "_train_batch_size", self.args.train_batch_size),
            self.args.world_size, self.args.gradient_accumulation_steps)
        rank0_print("[AW-NeuSFT] Class-homogeneous optimizer windows; %d repeated padding samples/epoch."
                    % sampler.padding_count)
        return sampler

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        parameters = dict(self.model.named_parameters())
        groups = []
        for name, parameter in parameters.items():
            if not parameter.requires_grad:
                continue
            if not name.endswith(".mlp.down_proj.weight"):
                raise RuntimeError("Unexpected trainable parameter outside down_proj: " + name)
            union = sorted({column for masks in self.neuron_masks.values()
                            if name in masks
                            for column in torch.nonzero(masks[name] > 0, as_tuple=False).flatten().tolist()})
            if not union:
                raise RuntimeError("Trainable down_proj has no selected columns: " + name)
            groups.append({"params": [parameter], "name": name, "column_ids": union,
                           "class_weights": {category: [float(masks[name][column])
                               if name in masks else 0.0 for column in union]
                               for category, masks in self.neuron_masks.items()}})
        self.optimizer = SparseColumnMaskedAdamW(
            groups, lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon, weight_decay=self.args.weight_decay)
        self._aw_optimizer = self.optimizer
        for group in groups:
            parameter = group["params"][0]
            self._aw_gradient_hooks.append(parameter.register_hook(
                lambda gradient, p=parameter: self._aw_optimizer.hard_mask_gradient(p, gradient)))
        return self.optimizer

    def training_step(self, model, inputs, *args, **kwargs):
        inputs = dict(inputs)
        categories = {canonical_disaster_type(value)
                      for value in inputs.pop("disaster_types", [])}
        category = next(iter(categories)) if len(categories) == 1 else None
        codebook = {"fire": 0, "flood": 1, "landslide": 2, "volcano": 3}
        code = codebook.get(category, -1)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            local = torch.tensor([code], dtype=torch.int64, device=self.args.device)
            collected = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather(collected, local)
            codes = [int(value.item()) for value in collected]
            if min(codes) < 0 or len(set(codes)) != 1:
                raise ValueError("Each DDP rank and batch must use the same single disaster category; "
                                 "got category codes %s" % codes)
        if code < 0 or category not in self.neuron_masks:
            raise ValueError("A training batch needs one known category with a neuron file; got %s"
                             % sorted(categories))
        if self._aw_window_category is not None and self._aw_window_category != category:
            raise ValueError("Mixed disaster categories inside one gradient-accumulation window")
        self._aw_window_category = category
        if self._aw_optimizer is None:
            self.create_optimizer()
        self._aw_optimizer.set_category(category)
        return super().training_step(model, inputs, *args, **kwargs)

    def compute_loss(self, model, inputs, *args, **kwargs):
        # Metadata is consumed by training_step and never forwarded to the VLM.
        inputs = dict(inputs)
        inputs.pop("disaster_types", None)
        return super().compute_loss(model, inputs, *args, **kwargs)


def configure_aw_neurons(model, disaster_neuron_map):
    masks = {category: build_neuron_weights(model, neurons)
             for category, neurons in disaster_neuron_map.items() if neurons}
    if not masks:
        raise ValueError("Provide at least one --neuron_*_file for AW-NeuSFT")
    model.requires_grad_(False)
    parameters = dict(model.named_parameters())
    union_names = {name for class_masks in masks.values() for name in class_masks}
    for name in union_names:
        parameters[name].requires_grad_(True)
    rank0_print("[AW-NeuSFT] All other parameters frozen; only down_proj columns are updated.")
    union_elements = 0
    for name in union_names:
        union = set()
        for class_masks in masks.values():
            if name in class_masks:
                union.update(torch.nonzero(class_masks[name] > 0, as_tuple=False).flatten().tolist())
        union_elements += parameters[name].shape[0] * len(union)
    for category, class_masks in masks.items():
        neuron_count = sum(int((mask > 0).sum()) for mask in class_masks.values())
        element_count = sum(parameters[name].shape[0] * int((mask > 0).sum())
                            for name, mask in class_masks.items())
        rank0_print("[AW-NeuSFT] %s: %d neurons, %d effective updated scalar coordinates/step, mask sum=%.12g"
                    % (category, neuron_count, element_count,
                       sum(float(mask.sum()) for mask in class_masks.values())))
    rank0_print("[AW-NeuSFT] All-category union: %d scalar coordinates; model parameter shapes unchanged."
                % union_elements)
    return masks


def validate_aw_configuration(model_args, training_args):
    """Reject wrappers that replace/flatten the Parameters this optimizer owns."""
    if not model_args.freeze_backbone:
        raise ValueError("This AW-NeuSFT script requires --freeze_backbone True")
    if model_args.tune_mm_mlp_adapter or training_args.lora_enable or training_args.bits != 16:
        raise ValueError("AW-NeuSFT requires the original 16-bit model without LoRA/adapter-only tuning")
    if training_args.deepspeed:
        raise ValueError("Strict per-neuron optimizer-state freezing is not compatible with DeepSpeed/ZeRO "
                         "parameter flattening in this implementation. Remove --deepspeed; use a single "
                         "process or torchrun DDP instead. Existing CLI options otherwise remain valid.")
    if training_args.fsdp:
        raise ValueError("FSDP is unsupported; use ordinary unsharded DDP for strict column freezing")
    if getattr(training_args, "n_gpu", 0) > 1 and training_args.world_size == 1:
        raise ValueError("DataParallel is unsupported; use torchrun --nproc_per_node=N for DDP")
    if str(training_args.optim).split(".")[-1].lower() not in ("adamw_torch", "adamw_hf"):
        # Enum values in some Transformers versions stringify as OptimizerNames.ADAMW_TORCH.
        value = str(getattr(training_args.optim, "value", training_args.optim)).lower()
        if value not in ("adamw_torch", "adamw_hf"):
            raise ValueError("AW-NeuSFT implements AdamW; select --optim adamw_torch")
    if training_args.remove_unused_columns:
        raise ValueError("Set --remove_unused_columns False so disaster_type metadata is preserved")
    if training_args.load_best_model_at_end:
        raise ValueError("Set --load_best_model_at_end False: replacing only the public model with an "
                         "earlier checkpoint would desynchronize its FP32 optimizer master weights. "
                         "Evaluate/load the desired complete checkpoint after training instead.")


def train(attn_implementation=None):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    validate_aw_configuration(model_args, training_args)
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig
        bnb_model_from_pretrained_args.update(dict(
            device_map={"": training_args.device},
            load_in_4bit=training_args.bits == 4,
            load_in_8bit=training_args.bits == 8,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                llm_int8_skip_modules=["mm_projector"],
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type # {'fp4', 'nf4'}
            )
        ))

    if model_args.vision_tower is not None:
        if 'mpt' in model_args.model_name_or_path:
            config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
            config.attn_config['attn_impl'] = training_args.mpt_attn_impl
            model = LlavaMptForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                config=config,
                cache_dir=training_args.cache_dir,
                **bnb_model_from_pretrained_args
            )
        else:
            model = LlavaLlamaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
                **bnb_model_from_pretrained_args
            )
    else:
        model = transformers.LlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            **bnb_model_from_pretrained_args
        )
    model.config.use_cache = False

    # Fixed category-specific global TopK files, produced by localization.
    disaster_neuron_map = {
        "fire": load_neurons_simple(model_args.neuron_fire_file),
        "flood": load_neurons_simple(model_args.neuron_flood_file),
        "landslide": load_neurons_simple(model_args.neuron_landslide_file),
        "volcano": load_neurons_simple(model_args.neuron_volcano_file),
    }

    if training_args.bits in [4, 8]:
        from peft import prepare_model_for_kbit_training
        model.config.torch_dtype=(torch.float32 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing)

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_all_linear_names(model),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA adapters...")
        model = get_peft_model(model, lora_config)

    if 'mpt' in model_args.model_name_or_path:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right"
        )
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if model_args.version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )
    elif model_args.version == "v0.5":
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    if model_args.vision_tower is not None:
        model.get_model().initialize_vision_modules(
            model_args=model_args,
            fsdp=training_args.fsdp
        )

        vision_tower = model.get_vision_tower()
        vision_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

        data_args.image_processor = vision_tower.image_processor
        data_args.is_multimodal = True

        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.tokenizer_padding_side = tokenizer.padding_side
        model.config.tokenizer_model_max_length = tokenizer.model_max_length

        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False

        if training_args.bits in [4, 8]:
            model.get_model().mm_projector.to(dtype=compute_dtype, device=training_args.device)

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_projector_lr = training_args.mm_projector_lr
        training_args.use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer
        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if 'norm' in name:
                module = module.to(torch.float32)
            if 'lm_head' in name or 'embed_tokens' in name:
                if hasattr(module, 'weight'):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)

    data_module = make_supervised_data_module(tokenizer=tokenizer,
                                              data_args=data_args)

    # Freeze AFTER vision/tokenizer initialization, which can otherwise reopen
    # embeddings/projectors. Input activation gradients for checkpointing are
    # allowed, but embedding Parameters themselves remain frozen.
    neuron_masks = configure_aw_neurons(model, disaster_neuron_map)
    dataset_categories = {canonical_disaster_type(sample.get("disaster_type", "unknown"))
                          for sample in data_module["train_dataset"].list_data_dict}
    missing_categories = dataset_categories - set(neuron_masks)
    if missing_categories:
        raise ValueError("Dataset categories without valid neuron files: %s" % sorted(missing_categories))
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # 打印可训练参数
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rank0_print(f"\n===== 参数统计 =====")
    rank0_print(f"总参数: {total:,}")
    rank0_print(f"参与autograd的整张张量元素数: {trainable:,} ({trainable/total*100:.2f}%)；实际更新坐标数见各类统计")

    trainer = AWNeuronTrainer(model=model,
                    neuron_masks=neuron_masks,
                    tokenizer=tokenizer,
                    args=training_args,
                    **data_module)
    import time
    import json
    
    # ==================== 计算成本统计 ====================
    
    # 清空 CUDA 峰值显存记录
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    
    # 记录训练开始时间
    train_start_time = time.perf_counter()
    
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        train_output = trainer.train(resume_from_checkpoint=True)
    else:
        train_output = trainer.train()
    
    # 等待 GPU 上的异步操作完成
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    train_end_time = time.perf_counter()
    
    # 训练耗时
    training_time = train_end_time - train_start_time
    
    # GPU 显存
    if torch.cuda.is_available():
        peak_memory_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_memory_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
    else:
        peak_memory_allocated = 0
        peak_memory_reserved = 0
    
    # GPU 数量
    gpu_count = int(os.environ.get(
        "WORLD_SIZE",
        torch.cuda.device_count()
    ))
    
    # GPU 小时数
    gpu_hours = training_time * gpu_count / 3600
    
    # Trainer 自带的训练指标
    train_metrics = train_output.metrics
    
    cost_results = {
        "training_time_seconds": training_time,
        "training_time_minutes": training_time / 60,
        "gpu_count": gpu_count,
        "gpu_hours": gpu_hours,
        "peak_memory_allocated_GB": peak_memory_allocated,
        "peak_memory_reserved_GB": peak_memory_reserved,
        "total_flos": train_metrics.get("total_flos", None),
        "train_samples_per_second": train_metrics.get(
            "train_samples_per_second", None
        ),
        "train_steps_per_second": train_metrics.get(
            "train_steps_per_second", None
        ),
    }
    
    rank0_print("\n========== 计算成本统计 ==========")
    for key, value in cost_results.items():
        rank0_print(f"{key}: {value}")
    
    if training_args.local_rank in [-1, 0]:
        os.makedirs(training_args.output_dir, exist_ok=True)
        with open(
            os.path.join(training_args.output_dir, "compute_cost.json"),
            "w"
        ) as f:
            json.dump(cost_results, f, indent=4)
    
    rank0_print("计算成本统计已保存。")


    # Masking is complete before optimizer.step returns, including the final
    # step. Evaluation/checkpoint saving never sees an unmasked intermediate.
    trainer.save_state()
    # Preserve final FP32 master/moments/column steps AND RNG/scheduler state.
    # save_model alone cannot resume the mixed-precision masked optimizer.
    trainer._save_checkpoint(model=trainer.model, trial=None)

    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters()
        )
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))
    else:
        safe_save_model_for_hf_trainer(trainer=trainer,
                                       output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
