import tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import checkpoint as c

class Archive(unittest.TestCase):
    def test_complete_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            folder=base/'drive'/'run'
            src=folder/'checkpoint'
            (src/'dataset_splits').mkdir(parents=True)
            for name in c.REQUIRED: (src/name).write_bytes(b'test-only')
            c.write(src/'training_config.json',dict(parent_epoch=8,model_version='V5.1',selected_epoch=1,checkpoint_accepted=True))
            for part in ['train','test','validation']:
                (src/'dataset_splits'/(part+'.csv')).write_text('id\n'+part+'\n')
            hashes={p.relative_to(src).as_posix():c.digest(p) for p in src.rglob('*') if p.is_file()}
            c.write(folder/'checkpoint_sha256.json',hashes)
            kit=base/'kit'
            (kit/'data').mkdir(parents=True)
            (kit/'models').mkdir()
            with patch.object(c,'WEIGHT',hashes['model.safetensors']),patch.object(c,'ROOT',kit):
                output=base/'assembled.zip'
                c.package(base/'drive',output)
                with zipfile.ZipFile(output) as z:
                    self.assertEqual(z.read('AksharBuddy-IndicBART/models/indicbart-v51-epoch1/model.safetensors'),b'test-only')
                    self.assertIn('AksharBuddy-IndicBART/data/checkpoint_splits/test.csv',z.namelist())
