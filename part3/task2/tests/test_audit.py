import json
import tempfile
import unittest
from pathlib import Path
from part3.task2.audit import audit_run
from part3.task2.common import fold_ids, split_ids, metrics, write_json


class AuditContract(unittest.TestCase):
    def test_artifact_audit_rejects_corruption_and_leakage(self):
        labels = [i % 2 for i in range(25000)]
        records = [{'label': label} for label in labels]
        splits = split_ids(labels, 0)
        splits['evaluation_used'] = splits['outer']
        rows = [{'id': i, 'label': labels[i], 'prediction': labels[i],
                 'p_positive_given_AB': float(labels[i]), 'raw_prediction': labels[i]}
                for i in splits['outer']]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_json(path / 'splits.json', splits)
            write_json(path / 'training_order.json', splits['training'][:16])
            write_json(path / 'metadata.json', {'args': {'effective_batch': 16},
                       'trainable_names': ['layer.lora_A.weight'], 'hub_kernels': False, 'gpu': 'fixture'})
            result = {'status': 'complete', 'pilot': False, 'model': '0.8b', 'method': 'lora',
                      'fold': 0, 'training': {'updates': 1}, 'baseline': metrics(rows), 'adapted': metrics(rows)}
            write_json(path / 'result.json', result)
            (path / 'adapter').mkdir()
            (path / 'adapter' / 'adapter_model.safetensors').touch()
            for kind in ['baseline', 'adapted']:
                (path / f'{kind}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            manifest = {'folds': fold_ids(25000)}
            self.assertTrue(audit_run(path, manifest, records)['passed'])
            write_json(path / 'training_order.json', splits['outer'][:16])
            with self.assertRaisesRegex(AssertionError, 'Non-training'):
                audit_run(path, manifest, records)
            write_json(path / 'training_order.json', splits['training'][:16])
            result['adapted']['accuracy'] = 0.1
            write_json(path / 'result.json', result)
            with self.assertRaisesRegex(AssertionError, 'Metrics mismatch'):
                audit_run(path, manifest, records)
