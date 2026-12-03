import unittest

from sglang.srt.managers.tokenizer_manager import (
    TokenizerManager,
    _slice_streaming_output_meta_info,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestTokenProbeStreaming(unittest.TestCase):
    def test_queued_chunks_keep_each_tokens_probe_row(self):
        chunks = []
        expected = [{"label_0": p} for p in (0.1, 0.2, 0.3)]
        for start, stop in ((0, 2), (2, 3), (3, 3)):
            meta = {"completion_tokens": stop}
            if start < stop:
                # The scheduler has already sliced these rows for this chunk.
                meta["token_probe_probs"] = expected[start:stop]
            _slice_streaming_output_meta_info(meta, start)
            chunks.append({"output_ids": list(range(start, stop)), "meta_info": meta})

        out = TokenizerManager._coalesce_streaming_chunks(None, chunks, "rid")
        self.assertEqual(out["output_ids"], [0, 1, 2])
        self.assertEqual(out["meta_info"]["token_probe_probs"], expected)
        self.assertEqual(out["meta_info"]["completion_tokens"], 3)

    def test_chunks_without_a_probe_omit_scores(self):
        chunks = [{"output_ids": [i], "meta_info": {}} for i in (1, 2)]
        out = TokenizerManager._coalesce_streaming_chunks(None, chunks, "rid")
        self.assertNotIn("token_probe_probs", out["meta_info"])
