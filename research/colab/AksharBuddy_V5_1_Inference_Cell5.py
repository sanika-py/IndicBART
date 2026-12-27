"""Cell 5. Run after V5.2 Cell 4 retained V5.1. Inference only."""
import gc, time, re, hashlib, json, tempfile, zipfile, unicodedata, shutil
from pathlib import Path
from difflib import SequenceMatcher
import pandas as pd
from collections import Counter
import numpy as np

EMBEDDER='intfloat/multilingual-e5-small'
MIN_COS=0.85
LANG=('en','hi','mr')
METHODS={'greedy':(1,1,1.),'beam4':(4,1,1.),'short4':(4,1,0.75),'beam8':(8,8,1.)}
NAME='AksharBuddy_V5_1_Inference_Evaluation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(s):
    t=unicodedata.normalize('NFC',str(s)).casefold().replace('़','')
    return ' '.join(''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in t).split())
def plain(s):return ''.join(c for c in norm(s) if unicodedata.category(c)[0] in 'LMN')
def sim(x,y):return SequenceMatcher(None,plain(x),plain(y),autojunk=False).ratio()
def nums(s):return re.findall(r'\d+(?:[.,]\d+)*',norm(s))
MONTH={w:i for i,g in enumerate(['january जनवरी जानेवारी','february फरवरी फेब्रुवारी','march मार्च','april अप्रैल एप्रिल','may मई मे','june जून','july जुलाई जुलै','august अगस्त ऑगस्ट','september सितंबर सितम्बर सप्टेंबर','october अक्टूबर ऑक्टोबर','november नवंबर नवम्बर नोव्हेंबर','december दिसंबर दिसम्बर डिसेंबर'],1) for w in g.split()}
def dates(s):
    s=norm(s)
    p='|'.join(sorted(MONTH,key=len,reverse=True))
    d=[(int(n),MONTH[m]) for n,m in re.findall(r'(?<!\d)(\d{1,2})\s+('+p+r')(?:पासून|नंतरही|नंतर)?(?=$|[\s.,:;।!?/—-])',s)]
    return d+re.findall(r'\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b',s)
def parts(s):return [x.strip() for x in re.split(r'[।!?]+|\.(?=\s|$)',norm(s)) if x.strip()]
def sentlen(s):return max([len(p.split()) for p in parts(s)]+[0])
def features(s):
    s=norm(s)
    def has(p):return bool(re.search(p,s))
    upper=has(r'at most|up to|maximum|no more than|not (?:be )?(?:more than|exceed)|cannot exceed|or fewer|ज्यादा से ज्यादा|अधिकतम|से (?:अधिक|ज्यादा) नहीं|जास्तीत जास्त|कमाल|पेक्षा (?:अधिक|जास्त) (?:नस|नाही)')
    t=re.sub(r'no more than|not exceed|cannot exceed|not (?:be )?more than|से (?:अधिक|ज्यादा) नहीं|पेक्षा (?:अधिक|जास्त) (?:नसावे|नसावी|नाही)','',s)
    neg=bool(re.search(r"\b(?:no|not|never|unable|cannot|neither|nor|without)\b|n['’]t\b|नहीं|नही(?:\s|$)|नाही|नसत|नसले|नसेल|नसून|नव्ह|नको|(?:^|\s)(?:न|मत)(?=\s|$)",t))
    return dict(negation=neg,limit=upper,
        uncertainty=has(r'\b(?:might|perhaps|probably|possibly|proposed|likely|may(?!\s*\d))\b|शायद|संभावना|शक्यता|कदाचित|प्रस्तावित') if not dates(s) and not upper else has(r'\b(?:might|perhaps|probably|possibly|proposed|likely)\b|शायद|संभावना|शक्यता|कदाचित'),
        obligation=has(r'\b(?:must|required|mandatory|compulsory|have to|need to)\b|अनिवार्य|जरूरी|आवश्यक|होना होगा|बंधनकारक|गरजेचे|लागेल') if not upper else False,
        next_month=has(r'next month|अगले (?:महीने|माह)|आगामी माह|पुढ(?:ील|च्या) महिन'),
        next_week=has(r'next week|अगले (?:हफ्ते|सप्ताह)|आगामी सप्ताह|पुढ(?:ील|च्या) आठवड'),
        decision=has(r'\bdecided\b|निर्णय|फैसला|ठरवले'))
def screen(x,y,lang):
    a,b=features(x),features(y)
    f=[k for k in a if a[k]!=b[k]]
    if nums(x)!=nums(y):f.append('numbers_or_order')
    if dates(x)!=dates(y):f.append('dates')
    if x.count('₹')!=y.count('₹') or x.count('%')!=y.count('%'):f.append('units')
    if not plain(y):f.append('empty')
    if not re.search('[a-zA-Z]' if lang=='en' else '[अ-ह]',y):f.append('script')
    if len(set(parts(y)))<len(parts(y)):f.append('repeat')
    if not .45<=len(plain(y))/max(1,len(plain(x)))<=1.65:f.append('length')
    return f
def data(env):
    root=Path(env['root52'])
    parent=Path(env['local_v51_model'])
    cfg=json.loads((parent/'training_config.json').read_text())
    assert cfg['model_version']=='V5.1' and cfg['selected_epoch']==1 and cfg['checkpoint_accepted'] and cfg['parent_epoch']==8
    check=json.loads((root/'training_config.json').read_text())
    assert check['checkpoint_accepted'] is False and check['model_version']=='V5.1','Expected Cell 4 fallback.'
    meta=json.loads((root/'replay_manifest.json').read_text())
    def read(k):
        p=root/'dataset_splits'/(k+'.csv')
        assert sha(p)==meta['sha256'][k],k
        return pd.read_csv(p,dtype=str,keep_default_na=False)
    v=read('validation');old=read('v51_retention_validation');train=read('train')
    assert len(v)==120 and len(old)==1003 and len(train)==1350
    seen={plain(s) for k in ['complex_text','simple_text'] for s in train[k]}
    v=v.assign(dataset='v52_validation')
    diag=pd.DataFrame(DIAG).assign(dataset='diagnostic15',skill='diagnostic')
    assert not seen.intersection(map(plain,list(v.complex_text)+list(diag.complex_text)))
    seen.update(map(plain,list(v.complex_text)+list(diag.complex_text)))
    samples=[]
    for l in LANG:
        pool=old[old.language.eq(l)].copy()
        pool=pool[pool.complex_text.map(plain)!=pool.simple_text.map(plain)]
        pool=pool.sort_values('id').sample(frac=1,random_state=42)
        pool['pos']=pool.groupby('domain').cumcount()
        n=0
        for r in pool.sort_values('pos',kind='stable').to_dict('records'):
            if plain(r['complex_text']) in seen or plain(r['simple_text']) in seen:continue
            samples.append(r);seen.add(plain(r['complex_text']));n+=1
            if n==30:break
        assert n==30
    old=pd.DataFrame(samples).assign(dataset='v51_validation')
    frame=pd.concat([v,old,diag],ignore_index=True).fillna('')
    assert frame.id.is_unique and frame.language.value_counts().eq(75).all() and len(frame)==225
    baseline=pd.read_csv(root/'validation_epoch_0.csv',keep_default_na=False).set_index('id').prediction.to_dict()
    return parent,frame,baseline

def summarize(df,keys):
    rows=[]
    for g,t in df.groupby(keys,sort=False):
        d=dict(zip(keys,g if isinstance(g,tuple) else [g]))
        d.update(n=len(t),copies=int(t.copied.sum()),copy_pct=100*t.copied.mean(),
            near_only_pct=100*t.near_only.mean(),changed=int((~t.copied).sum()),
            flags=int(t.rule_flag.sum()),negation_flags=int(t.negation_flag.sum()),
            limit_flags=int(t.limit_flag.sum()),numeric_n=int(t.numeric.sum()),
            number_flags=int(t.number_flag.sum()),date_n=int(t.dated.sum()),date_flags=int(t.date_flag.sum()),
            fallbacks=int(t.fallback.sum()),mean_changed_cos=t.loc[~t.copied,'cosine'].mean(),
            changed_low_cos=int(t.low_cos.sum()),mean_reference_overlap=t.ref_overlap.mean(),
            mean_source_overlap=t.source_overlap.mean(),mean_longest_sentence=t.max_words.mean(),
            mean_source_longest=t.source_max_words.mean(),unflagged_changes=int(((~t.copied)&(~t.rule_flag)&(~t.low_cos)).sum()))
        rows.append(d)
    return pd.DataFrame(rows).round(5)

def compare(frame,preds,cos,base):
    rows=[];pool=[]
    for r in frame.itertuples():
        i=r.Index;x=r.complex_text
        def measure(y):
            f=screen(x,y,r.language)
            overlap=sim(x,y);copy=plain(x)==plain(y)
            score=cos.get((x,y),float('nan'))
            return dict(prediction=y,copied=copy,near_only=not copy and overlap>=.90,
                source_overlap=overlap,cosine=score,low_cos=bool(score<MIN_COS and not copy),
                max_words=sentlen(y),source_max_words=sentlen(x),rule_flag=bool(f),flags='|'.join(f),
                negation_flag='negation' in f,limit_flag='limit' in f,
                number_flag='numbers_or_order' in f,date_flag='dates' in f,
                numeric=bool(nums(x)),dated=bool(dates(x)))
        common=dict(dataset=r.dataset,id=r.id,language=r.language,skill=r.skill,complex_text=x)
        opts={}
        for method in METHODS:
            for j,y in enumerate(preds[method][i]):
                if y in opts:continue
                m=measure(y)
                # Only source, candidate and model rank inform selection.
                safe=not m['rule_flag'] and not m['copied'] and (m['cosine']>=MIN_COS if cos else m['source_overlap']>=.70)
                reduction=max(-.5,min(.5,1-m['max_words']/max(1,m['source_max_words'])))
                semantic=m['cosine'] if cos else m['source_overlap']
                rank=.55*semantic+.17/(1+j)+.12*reduction+.16*min(.30,1-m['source_overlap'])/.30
                opts[y]=dict(**m,origin=method,beam_index=j+1,eligible=safe,rank_score=rank)
        viable=[m for m in opts.values() if m['eligible']]
        best=max(viable,key=lambda m:m['rank_score']) if viable else None
        for m in opts.values():pool.append(dict(**common,**m,selected=m is best))
        chosen={k:preds[k][i][0] for k in METHODS}
        chosen['guarded']=best['prediction'] if best else x
        for method,y in chosen.items():
            # References and previous outputs are consulted only after selection.
            rows.append(dict(**common,**measure(y),method=method,simple_text=r.simple_text,
                ref_overlap=sim(r.simple_text,y) if r.simple_text else np.nan,
                fallback=method=='guarded' and best is None,
                vs_cell4_same=(y==base[r.id]) if method=='beam4' and r.id in base else None))
    return pd.DataFrame(rows),pd.DataFrame(pool)

def export(folder,df,pool,meta):
    def save(t,name):t.to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig')
    save(df,'all_predictions');save(pool,'all_candidates')
    save(summarize(df,['dataset','language','method']),'by_language')
    save(summarize(df,['dataset','skill','method']),'by_skill')
    save(summarize(df,['dataset','method']),'by_dataset')
    summary=summarize(df,['method'])
    save(summary,'overall')
    wide=df.pivot(index='id',columns='method',values='prediction').reset_index()
    review=df[df.method=='guarded'].merge(wide,on='id',validate='one_to_one')
    review['changed_from_beam4']=review.beam4!=review.guarded
    review['review_priority']=review.changed_from_beam4.astype(int)*2+review.rule_flag.astype(int)+review.low_cos.astype(int)
    for col in ['facts_roles_correct','negation_correct','easier_to_read','preferred_method','review_notes']:review[col]=''
    save(review.sort_values('review_priority',ascending=False),'side_by_side_review')
    save(df[df.rule_flag|df.low_cos],'flagged_for_review')
    save(df[df.dataset=='diagnostic15'],'diagnostics')
    save(pool.groupby(['dataset','language','id']).agg(unique_candidates=('prediction','size'),eligible_rewrites=('eligible','sum')).reset_index(),'candidate_coverage')
    assert len(df)==225*5 and len(review)==225
    meta['beam4_exact_agreement_with_cell4']=int(df.vs_cell4_same.eq(True).sum())
    (folder/'run.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,default=str))
    (folder/'README.txt').write_text("""Validation-only decoding experiment. No weight changes. No held-out test rows.
Use by_dataset.csv before overall.csv. The diagnostic set is small and has no references.
Copy = identical after normalization. Near-only = changed with >=90% normalized character similarity.
References are used only for reporting. Low cosine, negation, numbers, units, limits and dates are screening flags.
A high cosine cannot certify meaning or detect every reversal. Dates cover day-month names and numeric patterns.
Check edits, subjects, conditions, roles, readability and timing manually in side_by_side_review.csv.
Guarded chooses among unique outputs of all runs. A fallback returns the original input. Inspect all_candidates.csv for rejected outputs.
Latency is batched generation cost per item, not app response time. Guarded incurs all four searches plus scoring.
""",encoding='utf8')
    path=folder.parent/(NAME+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in folder.iterdir():z.write(p,p.name)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(pd.read_csv(z.open('all_predictions.csv')))==1125
    print(summary[['method','n','copies','copy_pct','near_only_pct','flags','fallbacks','changed_low_cos']].to_string(index=False))
    print('Beam4 exact matches to Cell 4:',meta['beam4_exact_agreement_with_cell4'],'/120')
    return path
DIAG = [{'id': 'en_1', 'language': 'en', 'complex_text': 'The implementation of the revised curriculum will commence next month.'}, {'id': 'en_2', 'language': 'en', 'complex_text': 'Students who fail to submit their assignments before the deadline will not be eligible for evaluation.'}, {'id': 'en_3', 'language': 'en', 'complex_text': 'Excessive consumption of electricity contributes to environmental degradation.'}, {'id': 'en_4', 'language': 'en', 'complex_text': 'The examination originally scheduled for 15 January has been postponed to 20 January.'}, {'id': 'en_5', 'language': 'en', 'complex_text': 'Despite experiencing considerable difficulties, she successfully completed the project.'}, {'id': 'hi_1', 'language': 'hi', 'complex_text': 'विद्यालय के प्रशासन ने आगामी सप्ताह से नवीन नियम लागू करने का निर्णय लिया है।'}, {'id': 'hi_2', 'language': 'hi', 'complex_text': 'अत्यधिक वर्षा के कारण शहर के विभिन्न क्षेत्रों में जलभराव हो गया है।'}, {'id': 'hi_3', 'language': 'hi', 'complex_text': 'विद्यार्थियों को परीक्षा प्रारंभ होने से 30 मिनट पूर्व उपस्थित होना अनिवार्य है।'}, {'id': 'hi_4', 'language': 'hi', 'complex_text': 'वायु प्रदूषण का मानव स्वास्थ्य पर प्रतिकूल प्रभाव पड़ता है।'}, {'id': 'hi_5', 'language': 'hi', 'complex_text': 'आर्थिक कठिनाइयों के बावजूद उसने अपनी शिक्षा जारी रखी।'}, {'id': 'mr_1', 'language': 'mr', 'complex_text': 'शाळेच्या प्रशासनाने पुढील महिन्यापासून नवीन नियम लागू करण्याचा निर्णय घेतला आहे.'}, {'id': 'mr_2', 'language': 'mr', 'complex_text': 'अतिवृष्टीमुळे शहरातील अनेक भागांमध्ये पाणी साचले आहे.'}, {'id': 'mr_3', 'language': 'mr', 'complex_text': 'विद्यार्थ्यांनी परीक्षा सुरू होण्यापूर्वी 30 मिनिटे उपस्थित राहणे बंधनकारक आहे.'}, {'id': 'mr_4', 'language': 'mr', 'complex_text': 'पर्यावरणाचे संरक्षण करण्यासाठी वृक्षारोपण करणे आवश्यक आहे.'}, {'id': 'mr_5', 'language': 'mr', 'complex_text': 'आर्थिक अडचणी असूनही तिने आपले शिक्षण सुरू ठेवले.'}]

def run(env):
    from google.colab import files
    import torch, transformers
    from transformers import AlbertTokenizer,MBartForConditionalGeneration,AutoModel,AutoTokenizer
    from tqdm.auto import tqdm
    if not torch.cuda.is_available():raise RuntimeError('A GPU is required. Use the same runtime as Cell 4.')
    parent,frame,baseline=data(env)
    folder=Path(tempfile.mkdtemp(prefix='ab51_decode_',dir='/content'))/NAME
    folder.mkdir()
    print('V5.1 Epoch 1 | no training |',folder)
    print(pd.crosstab(frame.dataset,frame.language))
    tok=AlbertTokenizer.from_pretrained(parent,local_files_only=True,do_lower_case=False,keep_accents=True)
    model=env.get('model52')
    if model is None:
        model=MBartForConditionalGeneration.from_pretrained(parent,local_files_only=True,use_safetensors=True)
    else:
        # Explicit reload to prevent any stale notebook weights from affecting comparisons.
        model.cpu()
        model=MBartForConditionalGeneration.from_pretrained(parent,local_files_only=True,use_safetensors=True)
    model.cuda().eval()
    env['model52']=model
    lid={l:tok.convert_tokens_to_ids('<2'+l+'>') for l in LANG}
    assert lid=={'en':64004,'hi':64006,'mr':64009}
    pad,bos,eos=[tok.convert_tokens_to_ids(x) for x in ['<pad>','<s>','</s>']]
    seq=[tok.encode(r.complex_text,add_special_tokens=False)+[eos,lid[r.language]] for r in frame.itertuples()]
    assert max(map(len,seq))<=256
    batches=[]
    for lang in LANG:
        indices=sorted(frame.index[frame.language.eq(lang)],key=lambda i:len(seq[i]))
        for j in range(0,len(indices),6):batches.append((lang,indices[j:j+6]))
    @torch.inference_mode()
    def generate(lang,indices,params):
        beams,n,length=params
        x=torch.nn.utils.rnn.pad_sequence([torch.tensor(seq[i]) for i in indices],batch_first=True,padding_value=pad).cuda()
        extra=dict(length_penalty=length,early_stopping=True) if beams>1 else {}
        out=model.generate(input_ids=x,attention_mask=x.ne(pad).long(),decoder_start_token_id=lid[lang],
            pad_token_id=pad,bos_token_id=bos,eos_token_id=eos,forced_bos_token_id=None,
            forced_eos_token_id=eos,num_beams=beams,num_return_sequences=n,max_new_tokens=256,
            do_sample=False,use_cache=True,**extra)
        texts=[y.strip() for y in tok.batch_decode(out[:,1:],skip_special_tokens=True,clean_up_tokenization_spaces=False)]
        assert len(texts)==len(indices)*n
        return {i:texts[j*n:(j+1)*n] for j,i in enumerate(indices)}
    preds={};timing=[]
    for method,params in METHODS.items():
        generate('en',batches[0][1][:1],params)
        preds[method]={}
        for l,b in tqdm(batches,desc=method):
            torch.cuda.synchronize();start=time.perf_counter()
            preds[method].update(generate(l,b,params))
            torch.cuda.synchronize()
            timing.append(dict(method=method,language=l,n=len(b),seconds=time.perf_counter()-start))
    (folder/'raw_generation.json').write_text(json.dumps(preds,ensure_ascii=False),encoding='utf8')
    times=pd.DataFrame(timing).groupby(['method','language'],as_index=False).sum()
    times['batched_ms_per_input']=1000*times.seconds/times.n
    times.to_csv(folder/'timing.csv',index=False)
    pairs={(r.complex_text,y) for r in frame.itertuples() for k in METHODS for y in preds[k][r.Index]}
    texts=sorted({s for p in pairs for s in p})
    cos={};error='';revision=''
    start=time.perf_counter()
    print('Scoring unique texts with',EMBEDDER)
    try:
        et=AutoTokenizer.from_pretrained(EMBEDDER,trust_remote_code=False)
        em=AutoModel.from_pretrained(EMBEDDER,trust_remote_code=False,use_safetensors=True).eval().cuda()
        revision=getattr(em.config,'_commit_hash','')
        vectors={}
        with torch.inference_mode():
            for i in tqdm(range(0,len(texts),24),desc='Semantic screening'):
                chunk=texts[i:i+24]
                ins=et(['query: '+s for s in chunk],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
                y=em(**ins).last_hidden_state.float()
                mask=ins['attention_mask'].unsqueeze(-1)
                v=torch.nn.functional.normalize((y*mask).sum(1)/mask.sum(1).clamp_min(1),dim=1)
                vectors.update(zip(chunk,v.cpu().numpy()))
        cos={(x,y):float(vectors[x]@vectors[y]) for x,y in pairs}
        assert all(np.isfinite(s) for s in cos.values())
        del em
    except Exception as exc:
        cos={};error=type(exc).__name__
        print('Embedding check unavailable:',error,'Using rules + lexical overlap only. Cosine scores left blank.')
    elapsed=time.perf_counter()-start
    start=time.perf_counter()
    df,pool=compare(frame,preds,cos,baseline)
    meta=dict(checkpoint='V5.1 Epoch 1',gpu=torch.cuda.get_device_name(),torch=torch.__version__,
              transformers=transformers.__version__,generation_modes=METHODS,seed_for_sampling=42,
              max_new_tokens=256,do_sample=False,batch_size=6,embedding_model=EMBEDDER if cos else None,
              embedding_revision=revision,embedding_error=error,semantic_available=bool(cos),
              guarded_filter='cosine >=0.85' if cos else 'rules and lexical >=0.70 only',
              semantic_seconds_including_loading=elapsed,comparison_seconds=time.perf_counter()-start,
              generation_seconds=times.seconds.sum(),source_sha256=sha(Path(env['root52'])/'replay_manifest.json'))
    path=export(folder,df,pool,meta)
    dest=Path('/content/drive/MyDrive/AksharBuddy/IndicBART/V5_1/inference_evaluations')
    if Path('/content/drive/MyDrive').is_dir():
        try:
            dest=dest/folder.parent.name
            dest.mkdir(exist_ok=False,parents=True)
            copy=dest/path.name;shutil.copyfile(path,copy)
            if sha(copy)!=sha(path):raise IOError('Checksum mismatch')
            print('Verified Drive copy:',copy)
        except OSError as e:print('Drive backup failed. Download the local ZIP.',e)
    print('VERIFIED EVALUATION ZIP:',path)
    files.download(str(path))
    return path

if __name__=='__main__':
    inference_zip51=run(globals())
