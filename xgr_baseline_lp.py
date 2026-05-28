
import torch
import xgrammar as xgr
from typing import List
from transformers import LogitsProcessor


class XgrammarBaselineLP(LogitsProcessor):
    def __init__(
            self,
            eos_token_id: int,
            vocab_size: int,
            batch_matcher: xgr.BatchGrammarMatcher,
            matchers: List[xgr.GrammarMatcher]
    ):
        self.batch_size, self.eos_token_id = len(matchers), eos_token_id
        self._live_batches = list(range(len(matchers)))
        self._step_gt_0 = False

        self.bitmask = xgr.allocate_token_bitmask(len(matchers), vocab_size)
        self.batch_matcher, self.matchers = batch_matcher, matchers


    def accept_prefix(self, input_ids: torch.Tensor) -> bool:
        for in_id in range(input_ids.size(-1)):
            if not all(self.batch_matcher.batch_accept_token(
                [self.matchers[i] for i in self._live_batches], input_ids[self._live_batches, in_id].flatten().tolist()
            )):
                return False

        return True

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._step_gt_0:  # update MaskTranslator with tokens from prev. step
            self._live_batches = [i for i in self._live_batches if input_ids[i, -1] != self.eos_token_id]

            if self._live_batches:
                assert all(self.batch_matcher.batch_accept_token(
                    [self.matchers[i] for i in self._live_batches],
                    input_ids[self._live_batches, -1].flatten().tolist()
                ))
            else:
                return scores
        else:
            self._step_gt_0 = True

        self.batch_matcher.batch_fill_next_token_bitmask(self.matchers, self.bitmask, indices=self._live_batches)
        xgr.apply_token_bitmask_inplace(scores, self.bitmask.to(scores.device), indices=self._live_batches)

        return scores
