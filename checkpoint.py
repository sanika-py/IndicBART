"""Package only the accepted V5.1 export. All paths are relative to this repository."""
import csv,hashlib,json,shutil,sys,tempfile,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'models'/'indicbart-v51-epoch1'
WEIGHT='aba1df0e4b36920c8ab9aa383206d6e02927d9f047bc9c3b19198e3880ffbae2'
LANG={'en':64004,'hi':64006,'mr':64009}
REQUIRED={'model.safetensors','config.json','training_config.json','spiece.model','tokenizer_config.json'}
ALLOWED=REQUIRED|{'added_tokens.json','special_tokens_map.json','generation_config.json','tokenizer.json'}
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
def identity(folder,manifest):
    cfg=read(folder/'training_config.json')
    require(cfg.get('model_version')=='V5.1' and cfg.get('selected_epoch')==1 and
            cfg.get('parent_epoch')==8 and cfg.get('checkpoint_accepted') is True,'Wrong checkpoint lineage')
    require(manifest.get('model.safetensors')==WEIGHT,'Weights do not match Cell 7')
    require(REQUIRED<=manifest.keys(),'Incomplete checkpoint manifest')
def verify(folder=MODEL):
    hashes=read(folder/'verified_files.json')
    identity(folder,hashes)
    require(set(hashes)<=ALLOWED|{'inference_config.json'} and 'inference_config.json' in hashes,'Bad manifest')
    require({x.name for x in folder.iterdir()}==set(hashes)|{'verified_files.json'},'Model files changed')
    for name,h in hashes.items():
        require(digest(folder/name)==h,'Corrupt file '+name)
    return read(folder/'inference_config.json')
def build(export,repo=ROOT):
    src=export/'checkpoint'
    hashes=read(export/'checkpoint_sha256.json')
    identity(src,hashes)
    dest=repo/'models'/MODEL.name
    require(not dest.exists(),'A model is already present. Use a clean copy.')
    dest.mkdir(parents=True)
    for name in sorted(ALLOWED):
        if name in REQUIRED or (src/name).exists() or name in hashes:
            shutil.copyfile(src/name,dest/name)
            require(digest(dest/name)==hashes.get(name),'Checksum mismatch '+name)
    cfg=dict(version='5.1',model_status='experimental',model_name='AksharBuddy IndicBART V5.1 Epoch 1',
        supported_languages=list(LANG),language_tokens={l:'<2'+l+'>' for l in LANG},
        task_prefixes={l:'' for l in LANG},max_input_length=256,similarity_threshold=.97,
        generation=dict(num_beams=4,max_new_tokens=256,do_sample=False,early_stopping=True,
                        length_penalty=1.,no_repeat_ngram_size=0,repetition_penalty=1.))
    write(dest/'inference_config.json',cfg)
    write(dest/'verified_files.json',{p.name:digest(p) for p in dest.iterdir()})
    verify(dest)
    splits=repo/'data'/'checkpoint_splits'
    splits.mkdir(parents=True)
    ids=set()
    for part in ('train','validation','test'):
        rel='dataset_splits/'+part+'.csv'
        out=splits/(part+'.csv')
        shutil.copyfile(src/rel,out)
        require(digest(out)==hashes.get(rel),'Invalid checkpoint split '+rel)
        with out.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        keys={r['id'] for r in rows}
        require(rows and len(keys)==len(rows) and not keys.intersection(ids),'Split overlap or missing rows')
        ids.update(keys)
    write(splits/'sha256.json',{p.name:digest(p) for p in splits.iterdir()})
def package(parent,output):
    parent=Path(parent)
    require(not Path(output).resolve().is_relative_to(ROOT),"Choose an output path outside the source repository")
    if (parent/'checkpoint_sha256.json').exists(): choices=[parent]
    else: choices=sorted(parent.glob('*/checkpoint_sha256.json'),reverse=True)
    for x in choices:
        exp=x if x.is_dir() else x.parent
        if read(exp/'checkpoint_sha256.json').get('model.safetensors')==WEIGHT: break
    else: raise FileNotFoundError('Cannot find the evaluated V5.1 export in '+str(parent))
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        repo=Path(tmp)/'AksharBuddy-IndicBART'
        shutil.copytree(ROOT,repo,ignore=shutil.ignore_patterns('.git','__pycache__','.env*','.venv','dist','*.safetensors'))
        print('Verifying',exp,flush=True)
        build(exp,repo)
        with zipfile.ZipFile(output,'x',allowZip64=True) as z:
            for f in sorted(repo.rglob('*')):
                if f.is_file():
                    z.write(f,f.relative_to(repo.parent).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.safetensors' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(output) as z:
            require(z.testzip() is None,'Archive damaged')
            with z.open(repo.name+'/models/'+MODEL.name+'/model.safetensors') as f:
                require(hashlib.file_digest(f,'sha256').hexdigest()==WEIGHT,'Final weight hash failed')
    print('Verified complete repository',output)
if __name__=='__main__':
    if len(sys.argv)==3: package(sys.argv[1],sys.argv[2])
    else: verify(); print('Verified V5.1 Epoch 1')
