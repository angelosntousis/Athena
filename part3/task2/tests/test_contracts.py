import random
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from part3.task2.common import answer_loss, collate, fold_ids, messages, prompt_tokens, split_ids, stratified_prefix
from part3.task2.suite import choose_plan


class ToyTokenizer:
    pad_token_id = 0
    unk_token_id = None

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, text):
        return 200

    def apply_chat_template(self, msgs, **kwargs):
        assert kwargs['enable_thinking'] is False
        return self.encode(msgs[0]['content'] + '\nAssistant:')


class Contracts(unittest.TestCase):
    def test_exact_task1_folds(self):
        ids = list(range(25000))
        random.Random(0).shuffle(ids)
        expected = [part.tolist() for part in np.array_split(ids, 5)]
        self.assertEqual(fold_ids(25000), expected)

    def test_no_split_leakage_all_folds(self):
        labels = [i % 2 for i in range(25000)]
        outers = []
        for fold in range(5):
            s = split_ids(labels, fold)
            a, b, c = map(set, [s['training'], s['validation'], s['outer']])
            self.assertEqual((len(a), len(b), len(c)), (18000, 2000, 5000))
            self.assertFalse(a & b or a & c or b & c)
            self.assertEqual(len(a | b | c), 25000)
            outers.extend(s['outer'])
        self.assertEqual(sorted(outers), list(range(25000)))

    def test_prompt_matches_task1(self):
        self.assertEqual(messages('hello<br />world')[0]['content'],
            'What is the sentiment of this movie review? Pick a correct option.\n\n'
            'Review: """hello\nworld"""\n\nOptions:\nA. Positive\nB. Negative\n\nAnswer:')

    def test_truncation_keeps_options_and_answer(self):
        t = ToyTokenizer()
        ids, truncated = prompt_tokens(t, 'good ' * 1000, 256)
        self.assertTrue(truncated)
        self.assertLessEqual(len(ids) + 2, 256)
        self.assertIn('Options:\nA. Positive\nB. Negative\n\nAnswer:', t.decode(ids))

    def test_batch_encoding_template_return(self):
        class MappingTokenizer(ToyTokenizer):
            def apply_chat_template(self, msgs, **kwargs):
                return {'input_ids': [super().apply_chat_template(msgs, **kwargs)]}
        ids, _ = prompt_tokens(MappingTokenizer(), 'short review', 256)
        self.assertTrue(all(isinstance(i, int) for i in ids))

    def test_padding_and_loss_equal_full_masked_ce(self):
        t = ToyTokenizer()
        records = [{'prompt_ids': [3, 4], 'label': 1}, {'prompt_ids': [5, 6, 7, 8], 'label': 0}]
        inputs, labels = collate(records, t, training=True)
        self.assertEqual(labels.tolist(), [[-100, -100, -100, -100, 65, 200],
                                         [-100, -100, -100, -100, 66, 200]])
        self.assertEqual(inputs['attention_mask'].sum(1).tolist(), [4, 6])
        full = torch.randn(2, 6, 256, requires_grad=True)
        actual = answer_loss(full[:, -3:], labels)
        expected = F.cross_entropy(full[:, :-1].reshape(-1, 256), labels[:, 1:].reshape(-1), ignore_index=-100)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertEqual(torch.count_nonzero(full.grad[:, :3]).item(), 0)
        self.assertGreater(torch.count_nonzero(full.grad[:, 3:5]).item(), 0)

    def test_budget_requires_all_five_folds_for_both_models(self):
        pilot = {'baseline': {'seconds': 1, 'n': 64}, 'adapted': {'seconds': 1, 'n': 64},
                 'training': {'seconds': 4, 'seconds_per_update': 1}, 'total_seconds': 10}
        pilots = {(m, method): pilot for m in ['0.8b', '2b'] for method in ['lora', 'qlora']}
        with self.assertRaises(RuntimeError):
            choose_plan(pilots, budget=10)
        plan = choose_plan(pilots, budget=10000)
        self.assertEqual(plan['outer_folds'], list(range(5)))
        self.assertEqual(len(plan['arms']), 4)
        faster_quantized = {key: {**value, 'training': {**value['training'],
                            'seconds_per_update': 2 if key[1] == 'lora' else 1}}
                            for key, value in pilots.items()}
        smaller = choose_plan(faster_quantized, budget=4000)
        self.assertEqual({method for _, method in smaller['arms']}, {'qlora'})

    def test_tiny_qwen_padding_and_adapter_training(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(7)
        config = Qwen3_5TextConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                  linear_key_head_dim=16, linear_value_head_dim=16,
                  linear_num_key_heads=4, linear_num_value_heads=4,
                  layer_types=['linear_attention', 'full_attention'])
        model = get_peft_model(Qwen3_5ForCausalLM(config),
                 LoraConfig(r=2, lora_alpha=4, target_modules='all-linear', task_type='CAUSAL_LM'))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        tokenizer = ToyTokenizer()
        rows = [{'prompt_ids': [3, 4], 'label': 1}, {'prompt_ids': [5, 6, 7, 8], 'label': 0}]
        model.eval()
        single, _ = collate(rows[:1], tokenizer)
        batch, _ = collate(rows, tokenizer)
        with torch.no_grad():
            a = model(**single, use_cache=False, logits_to_keep=1).logits[0]
            b = model(**batch, use_cache=False, logits_to_keep=1).logits[0]
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
        before = model.get_input_embeddings().weight.detach().clone()
        model.train()
        params = [v for v in model.parameters() if v.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-3)
        inputs, labels = collate(rows, tokenizer, training=True)
        loss = answer_loss(model(**inputs, use_cache=False, logits_to_keep=3).logits, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()
        torch.testing.assert_close(before, model.get_input_embeddings().weight, rtol=0, atol=0)
        self.assertTrue(any(torch.count_nonzero(v).item() for n, v in model.named_parameters() if 'lora_B' in n))


if __name__ == '__main__':
    unittest.main()
