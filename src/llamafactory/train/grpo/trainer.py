# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import sys
from typing import Optional

import torch
from tqdm import tqdm
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ..ppo.trainer import CustomPPOTrainer


logger = get_logger(__name__)


class CustomGRPOTrainer(CustomPPOTrainer):
    r"""GRPO trainer that builds rewards from structure and answer accuracy."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        pattern = self.finetuning_args.grpo_structure_regex
        self._structure_pattern = re.compile(pattern) if pattern else None

    def ppo_train(self, resume_from_checkpoint: Optional[str] = None) -> None:
        if resume_from_checkpoint is not None:
            raise ValueError("`resume_from_checkpoint` will be supported in the future version.")

        total_train_batch_size = (
            self.args.per_device_train_batch_size
            * self.args.gradient_accumulation_steps
            * self.finetuning_args.ppo_buffer_size
            * self.args.world_size
        )
        if self.args.max_steps > 0:
            num_examples = total_train_batch_size * self.args.max_steps
            num_train_epochs = sys.maxsize
            max_steps = self.args.max_steps
            steps_in_epoch = self.args.max_steps
        else:
            len_dataloader = len(self.dataloader)
            num_examples = len(self.dataset)
            num_train_epochs = self.args.num_train_epochs
            max_steps = max(1, int(num_train_epochs * len_dataloader))
            steps_in_epoch = len_dataloader

        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        logger.info_rank0("***** Running GRPO training *****")
        logger.info_rank0(f"  Num examples = {num_examples:,}")
        logger.info_rank0(f"  Num Epochs = {num_train_epochs:,}")
        logger.info_rank0(f"  Instantaneous batch size per device = {self.args.per_device_train_batch_size:,}")
        logger.info_rank0(
            f"  Total train batch size (w. parallel, buffer, distributed & accumulation) = {total_train_batch_size:,}"
        )
        logger.info_rank0(f"  Gradient Accumulation steps = {self.args.gradient_accumulation_steps:,}")
        logger.info_rank0(f"  Num optimization epochs per batch = {self.finetuning_args.ppo_epochs:,}")
        logger.info_rank0(f"  Total training steps = {max_steps:,}")

        dataiter = iter(self.dataloader)
        loss_meter = self._create_loss_meter()
        reward_meter = self._create_reward_meter()
        self.callback_handler.on_train_begin(self.args, self.state, self.control)

        for step in tqdm(range(max_steps), disable=not self.is_local_process_zero()):
            try:
                batch = next(dataiter)
            except StopIteration:
                dataiter = iter(self.dataloader)
                batch = next(dataiter)

            self.model.eval()
            self.tokenizer.padding_side = "right"
            queries, responses, rewards = [], [], []

            for idx in range(0, self.config.batch_size, self.config.mini_batch_size):
                mini_batch = {
                    "input_ids": batch["input_ids"][idx : idx + self.config.mini_batch_size],
                    "attention_mask": batch["attention_mask"][idx : idx + self.config.mini_batch_size],
                    "labels": batch["labels"][idx : idx + self.config.mini_batch_size],
                }
                mini_batch_queries, mini_batch_responses = self.get_inputs(mini_batch)
                mini_batch_rewards = self.get_rewards(
                    mini_batch_queries,
                    mini_batch_responses,
                    mini_batch["labels"],
                )
                queries.extend(mini_batch_queries)
                responses.extend(mini_batch_responses)
                rewards.extend(mini_batch_rewards)

            if self.is_local_process_zero() and self.finetuning_args.grpo_log_samples:
                decoded_queries = self.tokenizer.batch_decode(queries, skip_special_tokens=True)
                decoded_responses = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
                for sample_idx, (query_text, response_text, reward) in enumerate(
                    zip(decoded_queries, decoded_responses, rewards)
                ):
                    reward_value = float(reward.item()) if isinstance(reward, torch.Tensor) else float(reward)
                    logger.info_rank0(
                        "GRPO sample step=%s idx=%s reward=%.6f\nquery:\n%s\nresponse:\n%s",
                        step,
                        sample_idx,
                        reward_value,
                        query_text,
                        response_text,
                    )

            self.model.train()
            stats = self.step(queries, responses, rewards)
            self.tokenizer.padding_side = "left"
            loss_meter.update(float(stats["ppo/loss/total"]), n=len(rewards))
            reward_meter.update(torch.stack(rewards).mean().item(), n=len(rewards))

            self.state.global_step += 1
            self.callback_handler.on_step_end(self.args, self.state, self.control)

            if self.is_local_process_zero() and (step + 1) % self.args.logging_steps == 0:
                logs = dict(
                    loss=round(loss_meter.avg, 4),
                    reward=round(reward_meter.avg, 4),
                    learning_rate=stats["ppo/learning_rate"],
                    epoch=round(step / steps_in_epoch, 2),
                )
                logger.info_rank0(str(logs))
                logs["step"] = step
                self.state.log_history.append(logs)
                self.callback_handler.on_log(self.args, self.state, self.control, logs)
                loss_meter.reset()
                reward_meter.reset()

            if (step + 1) % self.args.save_steps == 0:
                self.save_model(os.path.join(self.args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"))
                self.callback_handler.on_save(self.args, self.state, self.control)

            if self.control.should_epoch_stop or self.control.should_training_stop:
                break

        self.callback_handler.on_train_end(self.args, self.state, self.control)

    def _create_loss_meter(self):
        from ...extras.misc import AverageMeter

        return AverageMeter()

    def _create_reward_meter(self):
        from ...extras.misc import AverageMeter

        return AverageMeter()

    def get_rewards(
        self,
        queries: list["torch.Tensor"],
        responses: list["torch.Tensor"],
        labels: "torch.Tensor",
    ) -> list["torch.Tensor"]:
        structure_weight = self.finetuning_args.grpo_structure_reward_weight
        accuracy_weight = self.finetuning_args.grpo_accuracy_reward_weight
        response_texts = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
        label_tokens = labels.detach().cpu().tolist()

        rewards = []
        for response_tensor, response_text, label_seq in zip(responses, response_texts, label_tokens):
            response_ids = response_tensor.tolist()
            cleaned_labels = [token for token in label_seq if token != IGNORE_INDEX]
            accuracy = self._compute_accuracy(response_ids, cleaned_labels)
            structure = self._compute_structure_reward(response_text)
            reward_value = structure_weight * structure + accuracy_weight * accuracy
            rewards.append(torch.tensor(reward_value, dtype=torch.float32))

        return rewards

    def _compute_structure_reward(self, response_text: str) -> float:
        if self._structure_pattern is None:
            return 0.0
        return 1.0 if self._structure_pattern.search(response_text) else 0.0

    @staticmethod
    def _compute_accuracy(response_ids: list[int], label_ids: list[int]) -> float:
        if not label_ids:
            return 0.0
        max_len = len(label_ids)
        matches = 0
        for idx in range(max_len):
            if idx < len(response_ids) and response_ids[idx] == label_ids[idx]:
                matches += 1
        return matches / max_len
