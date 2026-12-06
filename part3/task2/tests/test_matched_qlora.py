import json
from pathlib import Path
import tempfile
import unittest
from part3.task2.common import write_json
from part3.task2.matched_qlora import command, check_match


class MatchedQLoRA(unittest.TestCase):
    def test_command_preserves_training_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref=Path(tmp)
            write_json(ref/'metadata.json', {'args': {'method':'lora','model':'2b',
                'fold':3,'seed':42,'steps':100,'rank':8,'lr':1e-4,'microbatch':2,
                'effective_batch':16,'eval_batch':8,'validation_size':256,
                'pilot':False,'checkpointing':True,'data_dir':'original-data','output':'old'}})
            cmd=command(ref, Path('new'))
            for key, value in [('method','qlora'),('steps','100'),('fold','3'),
                               ('data-dir','original-data'),('output','new'),('effective-batch','16')]:
                self.assertEqual(cmd[cmd.index('--'+key)+1], value)
            self.assertNotIn('--pilot',cmd)
            self.assertIn('--checkpointing',cmd)

    def test_matched_check_rejects_changed_order_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, out = Path(tmp)/'reference', Path(tmp)/'new'
            meta={'prepared_manifest_hash':'fixed','model':{'revision':'fixed'},
                  'split_hash':'fixed','gpu':'A100','versions':{'torch':'same'},
                  'source_sha256':{k:'same' for k in ('run.py','loading.py','common.py')},
                  'args':{'method':'lora','output':'old','steps':100,'seed':42}}
            after=json.loads(json.dumps(meta))
            after['args'].update(method='qlora',output='new')
            write_json(ref/'metadata.json',meta)
            write_json(out/'metadata.json',after)
            for folder in (ref,out):
                write_json(folder/'splits.json',{'training':[1,2],'outer':[3]})
                write_json(folder/'training_order.json',[1,2])
            check_match(ref,out)
            self.assertTrue(json.loads((out/'matched_check.json').read_text())['passed'])
            write_json(out/'training_order.json',[2,1])
            with self.assertRaisesRegex(AssertionError,'training_order'):
                check_match(ref,out)
            write_json(out/'training_order.json',[1,2])
            after['args']['steps']=64
            write_json(out/'metadata.json',after)
            with self.assertRaisesRegex(AssertionError,'steps'):
                check_match(ref,out)


if __name__ == '__main__':
    unittest.main()
