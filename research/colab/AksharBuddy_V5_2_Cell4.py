"""AksharBuddy V5.2, Colab Cell 4. Requires completed Cell 3."""
import hashlib, json, math, random, re, shutil, tempfile, unicodedata, gc
from pathlib import Path
from difflib import SequenceMatcher
import pandas as pd

LANGS=('en','hi','mr')
LR=1e-6
EPOCHS=3
SEED=42
RETENTION_LIMIT=1.05

def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text).casefold()
                   if unicodedata.category(c)[0] in 'LMN')

def assess(row,output):
    """Screening rules specific to the three Cell 2 validation families."""
    src,ref=row.complex_text,row.simple_text
    s=unicodedata.normalize('NFC',output).casefold()
    a,b=norm(output),norm(ref)
    neg=bool(re.search(r"\b(?:not|no|never|cannot|without|neither|nor)\b|n['’]t\b|नहीं|नहीँ|नाही|नसत|नसले|नाहीत|नव्ह|नसून",s))
    polarity=row.skill=='contrast' and neg!=(row.variant=='negative')
    limit=row.skill=='limit' and not re.search(
        r'at most|up to|maximum|no more than|not (?:be )?(?:more than|exceed)|cannot exceed|or fewer|ज़्यादा से ज़्यादा|ज्यादा से ज्यादा|अधिकतम|से अधिक नहीं|से ज़्यादा नहीं|जास्तीत जास्त|कमाल|पेक्षा अधिक नस|पेक्षा जास्त नस|पेक्षा जास्त नाही',s)
    def facts(x):
        return re.findall(r'₹?\s*\d+',re.sub(r'\s+(?=\d)','',x))
    numbers=facts(src)!=facts(output)
    date=False
    if row.skill=='ocr_fee':
        # The final number is the day. Marathi can attach a suffix to the month.
        def date_key(x):
            pairs=re.findall(r'(\d+)\s+([^\W\d_][^\s.,।;:!?]*)',x.casefold())
            return re.findall(r'\d+',x)[-1],pairs[-1][1].removesuffix('पासून') if pairs else ''
        day,month=date_key(src)
        date=not month or not re.search(r'(?<!\d)'+day+r'\s+'+re.escape(month)+r'(?:पासून)?(?=$|[\s.,।;:!?])',s)
    return dict(copied=int(a==norm(src)),empty=int(not a),polarity_flag=int(polarity),
                limit_flag=int(bool(limit)),number_flag=int(numbers),date_flag=int(date),
                similarity=SequenceMatcher(None,a,b,autojunk=False).ratio())

def decide(base,cur):
    issues=[]
    for key in ['v5_loss','v51_loss']:
        if cur[key]>base[key]*RETENTION_LIMIT:issues.append(key)
    for l in LANGS:
        for k in ['polarity_flag','limit_flag','number_flag','date_flag','empty']:
            name=l+'_'+k
            if cur[name]>base[name]:issues.append(name)
        if cur[l+'_similarity']<base[l+'_similarity']-0.02:issues.append(l+'_similarity')
    for k in ['neg_miss','neg_added','pair_collapse','copied']:
        if cur[k]>base[k]:issues.append(k)
    if cur['loss']>=base['loss']:issues.append('no validation loss improvement')
    if cur['empty']:issues.append('empty outputs')
    # Require at least one observable generation improvement.
    if not (cur['copied']<base['copied'] or cur['polarity_flag']<base['polarity_flag']
            or cur['similarity']>base['similarity']+0.001 or cur['limit_flag']<base['limit_flag']):
        issues.append('no generation gain')
    return issues

def run(env):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from transformers import MBartForConditionalGeneration, get_linear_schedule_with_warmup
    from tqdm.auto import tqdm
    if not torch.cuda.is_available():raise RuntimeError('Enable a GPU and run Cells 2 and 3.')
    prepared=Path(env['prepared52_dir'])
    parent=Path(env['local_v51_model'])
    tok=env['tokenizer52']
    ids=env['lang_ids52']
    meta=json.loads((prepared/'replay_manifest.json').read_text())
    assert meta['parent_epoch']==1 and ids==meta['language_ids']
    def read(name):
        path=prepared/(name+'.csv')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256'][name]:
            raise ValueError('Prepared file changed: '+name)
        return pd.read_csv(path,dtype=str,keep_default_na=False)
    train,val,old5,old51=map(read,['train','validation','v5_retention_validation','v51_retention_validation'])
    assert [len(train),len(val),len(old5),len(old51)]==[1350,120,2000,1003]
    assert train.training_origin.value_counts().to_dict()=={'V5.2':900,'V5':300,'V5.1':150}
    assert val.skill.value_counts().to_dict()=={'contrast':60,'limit':30,'ocr_fee':30}
    assert val.language.value_counts().eq(40).all()
    assert val.variant.value_counts().to_dict()=={'negative':30,'affirmative':30,'standalone':60}
    assert train.id.is_unique
    seen={norm(x) for col in ['complex_text','simple_text'] for x in train[col]}
    for frame in [val,old5,old51]:
        assert not seen.intersection(norm(x) for c in ['complex_text','simple_text'] for x in frame[c])
    cfg=json.loads((parent/'training_config.json').read_text())
    assert cfg['model_version']=='V5.1' and cfg['selected_epoch']==1 and cfg['checkpoint_accepted']
    root=Path(tempfile.mkdtemp(prefix='ab52_run_',dir='/content'))
    print('Local run folder:',root,flush=True)
    random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    # Reload the immutable parent on every run to avoid training twice on a retry.
    if env.get('model52') is not None:env['model52'].cpu()
    gc.collect();torch.cuda.empty_cache()
    model=MBartForConditionalGeneration.from_pretrained(parent,local_files_only=True,use_safetensors=True).cuda()
    env['model52']=model
    bf16=torch.cuda.is_bf16_supported()
    # FP32 fallback on T4. No unscaled FP16 training.
    bs=16 if torch.cuda.get_device_properties(0).total_memory>22*2**30 else 4
    accum=16//bs
    pad,bos,eos=[tok.convert_tokens_to_ids(t) for t in ['<pad>','<s>','</s>']]
    print(torch.cuda.get_device_name(), 'BF16:',bf16,'microbatch:',bs,'effective batch: 16')
    def encode(df):
        result=[]
        for r in df.itertuples():
            lid=ids[r.language]
            x=tok.encode(r.complex_text,add_special_tokens=False)
            y=tok.encode(r.simple_text,add_special_tokens=False)
            if not x or not y or max(len(x),len(y))>254:raise ValueError('Check token length: '+r.id)
            # Encoder ends with EOS and language. Decoder starts with language.
            result.append((torch.tensor(x+[eos,lid]),torch.tensor([lid]+y),torch.tensor(y+[eos])))
        return result
    tr,va,ret5,ret51=map(encode,[train,val,old5,old51])
    def stack(rows,k,value):
        return pad_sequence([r[k] for r in rows],batch_first=True,padding_value=value).cuda()
    def ce(rows,amp):
        x,d,y=stack(rows,0,pad),stack(rows,1,pad),stack(rows,2,-100)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
            loss=model(input_ids=x,attention_mask=x.ne(pad).long(),
                       decoder_input_ids=d,decoder_attention_mask=d.ne(pad).long(),
                       labels=y,use_cache=False,return_dict=True).loss
        if not torch.isfinite(loss).item():raise FloatingPointError('Nonfinite loss. Stop and reload parent.')
        return loss
    def tokens(rows):return sum(len(r[2]) for r in rows)
    @torch.no_grad()
    def evaluate_loss(data):
        total=0.
        data=sorted(data,key=lambda r:len(r[0])+len(r[2]))
        for i in range(0,len(data),bs):
            chunk=data[i:i+bs]
            total+=ce(chunk,False).item()*tokens(chunk)
        return total/tokens(data)
    @torch.no_grad()
    def validate(epoch):
        model.eval()
        print('Evaluating epoch',epoch,'on V5.2, V5 and V5.1 validation data...',flush=True)
        m=dict(epoch=epoch,loss=evaluate_loss(va),v5_loss=evaluate_loss(ret5),v51_loss=evaluate_loss(ret51))
        pred={}
        for lang in LANGS:
            idx=list(val.index[val.language==lang])
            for i in range(0,len(idx),min(bs,8)):
                keys=idx[i:i+min(bs,8)]
                x=stack([va[j] for j in keys],0,pad)
                z=model.generate(input_ids=x,attention_mask=x.ne(pad).long(),decoder_start_token_id=ids[lang],
                    pad_token_id=pad,bos_token_id=bos,eos_token_id=eos,forced_bos_token_id=None,
                    forced_eos_token_id=eos,max_new_tokens=256,num_beams=4,do_sample=False,early_stopping=True,use_cache=True)
                pred.update(zip(keys,tok.batch_decode(z[:,1:],skip_special_tokens=True,clean_up_tokenization_spaces=False)))
        results=val.copy()
        results['prediction']=[pred[i].strip() for i in val.index]
        scores=pd.DataFrame([assess(r,r.prediction) for r in results.itertuples()])
        results=pd.concat([results,scores],axis=1)
        results.to_csv(root/f'validation_epoch_{epoch}.csv',index=False,encoding='utf-8-sig')
        for l,frame in [('',results)]+[(l+'_',results[results.language==l]) for l in LANGS]:
            for c in scores:
                m[l+c]=float(frame[c].mean()) if c=='similarity' else int(frame[c].sum())
        paired=results[results.skill=='contrast'].copy()
        m['neg_miss']=int(paired[paired.variant=='negative'].polarity_flag.sum())
        m['neg_added']=int(paired[paired.variant=='affirmative'].polarity_flag.sum())
        paired['clean']=paired.prediction.map(norm)
        m['pair_collapse']=int(paired.groupby(['language','contrast_group']).clean.nunique().eq(1).sum())
        print({k:round(m[k],5) for k in ['loss','v5_loss','v51_loss','copied','neg_miss','neg_added','limit_flag','number_flag','date_flag','pair_collapse','similarity']},flush=True)
        return m
    base=validate(0)
    history=[dict(base,status='V5.1 baseline')]
    best=base;best_rank=None;stale=0
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    steps=math.ceil(len(tr)/16)*EPOCHS
    scheduler=get_linear_schedule_with_warmup(opt,math.ceil(steps*.05),steps)
    for epoch in range(1,EPOCHS+1):
        model.train()
        order=list(tr);random.Random(SEED+epoch).shuffle(order)
        total=0.
        for i in tqdm(range(0,len(order),16),desc=f'Epoch {epoch}/{EPOCHS}'):
            block=order[i:i+16]
            count=tokens(block)
            opt.zero_grad(set_to_none=True)
            for j in range(0,len(block),bs):
                chunk=block[j:j+bs]
                loss=ce(chunk,bf16)
                (loss*(tokens(chunk)/count)).backward()
                total+=loss.detach().item()*tokens(chunk)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();scheduler.step()
        opt.zero_grad(set_to_none=True)
        cur=validate(epoch)
        cur['training_loss']=total/tokens(tr)
        reasons=decide(base,cur)
        rank=(cur['polarity_flag'],cur['pair_collapse'],cur['limit_flag'],cur['number_flag']+cur['date_flag'],
              cur['copied'],-cur['similarity'],cur['loss'])
        if not reasons and (best_rank is None or rank<best_rank):
            best,best_rank,stale=cur,rank,0
            model.save_pretrained(root,safe_serialization=True)
            tok.save_pretrained(root)
            status='saved best candidate'
        else:
            stale+=1
            status=', '.join(reasons) or 'earlier candidate ranked higher'
        print('Epoch',epoch,status,flush=True)
        history.append(dict(cur,status=status))
        pd.DataFrame(history).to_csv(root/'training_history.csv',index=False)
        if stale>=2:
            print('Early stopping after two epochs without an accepted improvement.')
            break
    del opt,scheduler
    model.cpu()
    env.pop('model52',None)
    del model
    gc.collect();torch.cuda.empty_cache()
    accepted=best_rank is not None
    chosen=MBartForConditionalGeneration.from_pretrained(root if accepted else parent,local_files_only=True,use_safetensors=True)
    if not accepted:
        chosen.save_pretrained(root,safe_serialization=True);tok.save_pretrained(root)
    chosen.cuda().eval()
    splits=root/'dataset_splits';splits.mkdir()
    for name,h in meta['sha256'].items():
        src=prepared/(name+'.csv')
        if hashlib.sha256(src.read_bytes()).hexdigest()!=h:raise ValueError('Split changed: '+name)
        shutil.copyfile(src,splits/src.name)
    shutil.copyfile(prepared/'replay_manifest.json',root/'replay_manifest.json')
    config=dict(model_version='V5.2' if accepted else 'V5.1',attempted_version='V5.2',parent_version='V5.1',
        parent_epoch=1,selected_epoch=best['epoch'],checkpoint_accepted=accepted,seed=SEED,
        learning_rate=LR,maximum_epochs=EPOCHS,completed_epochs=len(history)-1,training_samples=len(train),
        corrective_training_samples=900,replay_samples=450,validation_samples=len(val),test_samples=120,
        replay_by_version=meta['origins'],optimizer='AdamW',loss_function='standard cross-entropy',
        weight_decay=0.01,warmup_ratio=.05,batch_size=16,microbatch=bs,gradient_accumulation=accum,
        mixed_precision_bf16=bf16,retention_loss_ratio_limit=RETENTION_LIMIT,baseline=base,selected=best,
        best_validation_loss=best['loss'],language_ids=ids,production_approved=False)
    (root/'training_config.json').write_text(json.dumps(config,indent=2))
    print('Selected V5.2 epoch '+str(best['epoch']) if accepted else 'NO V5.2 CHECKPOINT ACCEPTED. V5.1 Epoch 1 retained.')
    print('Local checkpoint and validation reports:',root)
    return dict(root52=root,model52=chosen,tokenizer52=tok,history52=pd.DataFrame(history),config52=config,
                v52_accepted=accepted)

# Colab entry
globals().update(run(globals()))
