import csv,unittest,json,zipfile,tempfile
from pathlib import Path
from unittest.mock import patch
import checkpoint as c
from launch import encode
from guards import problems

class Tests(unittest.TestCase):
    def test_training_format(self):
        class Tok:
            def encode(self,text,add_special_tokens): return [1,2] if not add_special_tokens else []
            def convert_tokens_to_ids(self,t): return 64001
        for l,i in c.LANG.items(): self.assertEqual(encode(Tok(),'x',l),[1,2,64001,i])
    def test_guards(self):
        for l,a,b in [('en','15 January to 20 January','15 January'),
                      ('hi','यह काम नहीं होगा।','यह काम होगा।'),
                      ('mr','पुढील महिन्यात नियम लागू होतील.','नियम लागू झाले.'),
                      ('en','16 animators and six to eight writers','16 animators and 16 writers')]:
            self.assertTrue(problems(a,b,l))
        self.assertFalse(problems('Classes commence today.','Classes begin today.','en'))
    def test_wrong_epoch(self):
        with tempfile.TemporaryDirectory() as t:
            src=Path(t)
            c.write(src/'training_config.json',dict(model_version='V5.1',selected_epoch=2,parent_epoch=8,checkpoint_accepted=True))
            with self.assertRaisesRegex(ValueError,'lineage'):
                c.identity(src,dict.fromkeys(c.REQUIRED,c.WEIGHT))
    def test_incomplete_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            src=Path(t)
            c.write(src/'training_config.json',dict(model_version='V5.1',selected_epoch=1,parent_epoch=8,checkpoint_accepted=True))
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                c.identity(src,{'model.safetensors':c.WEIGHT})
    def test_catalog(self):
        with (c.ROOT/'data/catalog.csv').open() as f:
            for row in csv.DictReader(f):
                p=c.ROOT/row['path']
                self.assertEqual(c.digest(p),row['sha256'])
                with p.open(encoding='utf-8-sig',newline='') as d: self.assertEqual(len(list(csv.DictReader(d))),int(row['rows']))
    def test_expected_hash(self):
        with zipfile.ZipFile(c.ROOT/'research/evaluation/AksharBuddy_V51_Cell7_Heldout.zip') as z:
            self.assertEqual(json.loads(z.read('run.json'))['weight_sha256']['model.safetensors'],c.WEIGHT)
    def test_packaging_and_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            src=root/'checkpoint'
            (src/'dataset_splits').mkdir(parents=True)
            for f in c.REQUIRED: (src/f).write_bytes(b'fixture')
            c.write(src/'training_config.json',dict(model_version='V5.1',selected_epoch=1,parent_epoch=8,checkpoint_accepted=True))
            for k in ['train','validation','test']:
                (src/'dataset_splits'/(k+'.csv')).write_text('id\n'+k+'\n')
            hashes={p.relative_to(src).as_posix():c.digest(p) for p in src.rglob('*') if p.is_file()}
            c.write(root/'checkpoint_sha256.json',hashes)
            with self.assertRaises(ValueError): c.identity(src,hashes)
            with patch.object(c,'WEIGHT',hashes['model.safetensors']):
                c.build(root,root)
                dest=root/'models'/c.MODEL.name
                (dest/'model.safetensors').write_bytes(b'bad')
                with self.assertRaises(ValueError): c.verify(dest)
