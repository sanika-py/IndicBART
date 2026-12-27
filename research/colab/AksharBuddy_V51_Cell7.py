"""Cell 7. Frozen holdout evaluation. Inference only."""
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
NAME='AksharBuddy_V51_Cell7_Heldout'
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

import base64,zlib,io
from functools import lru_cache
TEST_HASH='b2795deb7a697bf2bfc3e2e3331d83366a54c009583e1bcb45444af1fabadfb8'
AUDIT={'V5': 10000, 'V5.1': 3000, 'V5.2 other': 1020, 'Cell 4 train': 1350, 'Cell 4 validation': 120, 'Cell 5/6': 225, 'legacy': 267, 'diagnostic': 15}
SIX_HASH='902e2cb109c07074e197e97d1f99b42bdbf39d368275900f78ad6258610a2fad'
DATA7=b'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'
def words(x):return tuple(re.findall(r"[a-z]+(?:['’][a-z]+)?|[\u0900-\u0963]+|\d+|[^\s]",norm(x)))
# Directional, auditable edit inventory. All other tokens must match in sequence.
# Matched tokens are used for validation only. The returned text is always an
# existing candidate verbatim or the exact source. No ID or reference in ranking.
EDITS={
'en':"""displays|shows
, as does|. so does
, whereas|. but
participate|take part
has been allotted|has been given
have been allotted|have been given
was allotted|was given
remains unavailable|is unavailable
will commence|will begin
effective|starting
was unable to|could not
were unable to|could not
prior to|before
subsequent to|after
in order to|to
is required to|must
are required to|must
is permissible to|is allowed to
utilize|use
successfully completed|managed to complete
vol unteer|volunteer
thr ough|through""",
'hi':"""प्रत्येक|हर
एवं|और
परंतु|लेकिन
किंतु|लेकिन
अथवा|या
केवल|सिर्फ
तिथि|तारीख
स्थान :|जगह :
से अधिक नहीं|से ज्यादा नहीं
शेष देय|बाकी देय
प्रा प्त|प्राप्त
स्व यंसेवक|स्वयंसेवक
आरंभ|शुरू
प्रारंभ|शुरू
अनिवार्य|जरूरी
आवश्यक|जरूरी
पूर्व|पहले
आगामी सप्ताह|अगले सप्ताह
निर्णय लिया|फैसला लिया
प्रतिकूल प्रभाव|बुरा असर
विभिन्न|कई
आवंटित किए गए|दिए गए
एकत्र करने|जुटाने
सहायता|मदद
मुख्य रूप से|ज्यादातर
प्रायः|अक्सर
अत्यधिक वर्षा|बहुत बारिश
वैधता आरंभ|वैधता शुरू""",
'mr':"""पेक्षा अधिक नसावी|पेक्षा जास्त नसावी
केवळ|फक्त
दिनांक|तारीख
अंतिम वैध दिवस|शेवटचा वैध दिवस
न झाल्यास|नसेल तर
स्व यंसेवक|स्वयंसेवक
पाहता येते|बघता येते
पाहता येतो|बघता येतो
पाहता येते|दिसते
दिसत असले तरी|दिसते . पण
आवश्यक|गरजेचे
बंधनकारक|गरजेचे
करण्याचा निर्णय घेतला|करण्याचे ठरवले
विविध|वेगवेगळ्या
भागांमध्ये|भागांत
छायाचित्रात|फोटोत
छायाप्रतीत|झेरॉक्समध्ये
पुढील|पुढच्या"""}
rules={l:[(words(a),words(b),a+' → '+b) for a,b in (line.split('|') for line in s.splitlines())] for l,s in EDITS.items()}
def trace(src,out,lang):
    x,y=words(src),words(out)
    @lru_cache(None)
    def align(i,j):
        if i==len(x) or j==len(y):return () if i==len(x) and j==len(y) else None
        if x[i]==y[j]:
            tail=align(i+1,j+1)
            if tail is not None:return tail
        for a,b,desc in rules[lang]:
            if x[i:i+len(a)]==a and y[j:j+len(b)]==b:
                tail=align(i+len(a),j+len(b))
                if tail is not None:return (desc,)+tail
        return None
    return align(0,0)
def signature(text):
    t=norm(text)
    def find(rx):return tuple(re.findall(rx,t))
    t=t.replace('शेष देय','बाकी देय').replace('प्रा प्त','प्राप्त').replace('thr ough','through')
    t=t.replace('न झाल्यास','नसेल तर').replace('was unable to','could not').replace('were unable to','could not')
    t=t.replace('प्रत्येक दौर','हर दौर').replace('पेक्षा अधिक','पेक्षा जास्त').replace('से अधिक','से ज्यादा')
    t=t.replace('अंतिम वैध दिवस','शेवटचा वैध दिवस').replace('effective','starting')
    return {
      'number_currency_order':find(r'[₹$%€]|\d+(?:[.,:/-]\d+)*'),
      'time_units':find(r'\b(?:am|pm|minutes?|hours?|days?|weeks?|months?|years?)\b|सुबह|शाम|रात्री|सकाळी|दोपहर|मिनट|मिनिटे|तास|घंटे'),
      'date_role':find(r'\b(?:from|through|till|until|starting|before|after)\b|शेवटचा वैध दिवस|अंतिम मान्य दिन|पासून|नंतर'),
      'negation':find(r"\b(?:no|never|not|neither|without|cannot|unable|unavailable)\b|n['’]t|नहीं|नाही|नसेल|नसावी|नसून|नव्ह|(?<!\S)न(?=\s)"),
      'condition':find(r'\b(?:if|unless|provided|unavailable)\b|की स्थिति में|यदि|अगर|उपलब्ध|नसेल तर|झाल्यास'),
      'quantifier':find(r'\b(?:each|every|all|only|at least|at most|exceed)\b|हर दौर|प्रत्येक|से ज्यादा|पेक्षा जास्त|से कम|पेक्षा कमी'),
      'payment':find(r'\b(?:paid|received|due|monthly|balance|refund)\b|प्राप्त राशि|बाकी देय|हर महीने|खरीद राशि|जमा|दरमहा'),
      'modality':find(r'\b(?:must|might|may|could|should)\b|शक्यता|संभावना|शायद|सकती है')}
def evaluate(src,y,lang,cos,prev_flags,beam):
    a,b=signature(src),signature(y)
    reasons=[k for k in a if a[k]!=b[k]]
    if prev_flags:reasons.append('cell5:'+prev_flags)
    if not plain(y):reasons.append('empty')
    if cos<.90:reasons.append('low_similarity')
    edits=trace(src,y,lang)
    if edits is None:reasons.append('unverified_edit')
    elif not edits or plain(src)==plain(y):reasons.append('original_or_cosmetic')
    if re.search(r'\.\s*(?:but does|as does)\b',norm(y)):reasons.append('fragment')
    # Conservative: keeping the original scores 0; an edit must have a positive margin.
    gain=min(3,len(edits or ()))
    score=round(gain + .12/beam - 5*(1-cos),6)
    if score<=0:reasons.append('no_gain')
    return {'approved':not reasons,'reasons':';'.join(reasons),'edits':';'.join(edits or ()),'score':score}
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

def get_test():
    buf=zlib.decompress(base64.b64decode(DATA7))
    assert hashlib.sha256(buf).hexdigest()==TEST_HASH
    d=pd.read_csv(io.BytesIO(buf),dtype=str,keep_default_na=False)
    assert len(d)==120 and d.id.is_unique and d.language.value_counts().to_dict()==dict(en=40,hi=40,mr=40)
    assert d.skill.value_counts().to_dict()==dict(partial_scope=60,ocr_pending=30,reschedule=30)
    d['dataset']='v52_test'
    return d

def resolve(env):
    from google.colab import drive
    drive.mount('/content/drive')
    base=Path('/content/drive/MyDrive/AksharBuddy/IndicBART/V5_1')
    dirs=[]
    for key in ['V51_DIR','v51_drive_dir']:
        if env.get(key):dirs.append(Path(env[key]))
    if base.is_dir():dirs+=sorted(base.iterdir(),reverse=True)
    for d in dirs:
        if d.name=='checkpoint':d=d.parent
        p=d/'checkpoint';manifest=d/'checkpoint_sha256.json'
        if not manifest.is_file() or not (p/'training_config.json').is_file():continue
        cfg=json.loads((p/'training_config.json').read_text())
        if not (cfg.get('model_version')=='V5.1' and cfg.get('selected_epoch')==1 and cfg.get('parent_epoch')==8
                and cfg.get('checkpoint_accepted') is True and abs(float(cfg['best_validation_loss'])-3.0974138157914273)<1e-5):continue
        hashes=json.loads(manifest.read_text())
        local=Path(tempfile.mkdtemp(prefix='ab7_model_',dir='/content'))
        for f in p.iterdir():
            if f.is_file() and f.suffix in ['.json','.model','.txt','.safetensors']:
                dst=local/f.name
                shutil.copyfile(f,dst)
                with open(dst,'rb') as handle:
                    h=hashlib.file_digest(handle,'sha256').hexdigest()
                if hashes.get(f.name)!=h:raise IOError('Checkpoint checksum mismatch: '+f.name)
        assert list(local.glob('*.safetensors')) and (local/'spiece.model').is_file()
        print('Verified V5.1 Epoch 1:',p)
        return local,{k:v for k,v in hashes.items() if k.endswith('.safetensors')}
    raise FileNotFoundError('Set V51_DIR to the timestamped Drive backup folder containing checkpoint/ and checkpoint_sha256.json from V5.1 Cell 6.')

def rerank(frame,preds,cos):
    # Hide references, family labels and variants from the two selectors.
    blinded=frame[['id','language','complex_text','dataset']].assign(skill='',simple_text='')
    df,q=compare(blinded,preds,cos,{})
    scores=pd.DataFrame([evaluate(r.complex_text,r.prediction,r.language,r.cosine,r.flags,r.beam_index) for r in q.itertuples()])
    q=pd.concat([q,scores],axis=1)
    q['chosen']=False
    new=[]
    for uid,g in q.groupby('id',sort=False):
        good=g[g.approved].sort_values(['score','cosine','beam_index','prediction'],ascending=[False,False,True,True])
        if len(good):
            w=good.iloc[0];q.loc[w.name,'chosen']=True
            r=w.to_dict()
        else:
            x=g.iloc[0].complex_text
            r=dict(id=uid,language=g.iloc[0].language,dataset='v52_test',complex_text=x,prediction=x,
                   cosine=1.,copied=True,near_only=False,source_overlap=1.,rule_flag=False,flags='',
                   number_flag=False,date_flag=False,limit_flag=False,negation_flag=False,low_cos=False,
                   numeric=bool(nums(x)),dated=bool(dates(x)),max_words=sentlen(x),source_max_words=sentlen(x))
        r.update(method='cell6',fallback=good.empty)
        new.append(r)
    df=pd.concat([df,pd.DataFrame(new)],ignore_index=True)
    assert len(df)==720 and df.groupby('method').id.nunique().eq(120).all()
    lookup=frame.set_index('id')
    for col in ['skill','simple_text','variant','contrast_group']:df[col]=df.id.map(lookup[col])
    q['skill']=q.id.map(lookup.skill)
    df['ref_overlap']=[sim(r.simple_text,r.prediction) for r in df.itertuples()]
    df['exact_reference']=[plain(r.simple_text)==plain(r.prediction) for r in df.itertuples()]
    df['signature_alerts']=['|'.join(k for k,v in signature(x).items() if signature(y)[k]!=v) for x,y in zip(df.complex_text,df.prediction)]
    df['alert']=df.signature_alerts.ne('')|df.rule_flag|df.low_cos
    return df,q

def report(folder,df,q,meta):
    def save(t,n):t.to_csv(folder/(n+'.csv'),index=False,encoding='utf-8-sig')
    def table(keys):
        out=[]
        for key,g in df.groupby(keys,sort=False):
            changed=g[~g.copied]
            scopes=g[g.skill.eq('partial_scope')]
            cases=scopes.assign(txt=scopes.prediction.map(plain)).groupby(['language','contrast_group']).txt.nunique()
            values=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
            values.update(n=len(g),copied=int(g.copied.sum()),copy_pct=100*g.copied.mean(),
                near_only=int(g.near_only.sum()),rewritten=len(changed),fallbacks=int(g.fallback.sum()),
                alerts=int(g.alert.sum()),flagged_changes=int(changed.alert.sum()),negation_flags=int(g.negation_flag.sum()),
                numeric_n=int(g.numeric.sum()),number_flags=int(g.number_flag.sum()),dated_n=int(g.dated.sum()),
                date_flags=int(g.date_flag.sum()),scope_pairs=len(cases),collapsed_pairs=int(cases.eq(1).sum()),
                changed_cosine_mean=changed.cosine.mean(),reference_overlap=g.ref_overlap.mean(),
                reference_matches=int(g.exact_reference.sum()),mean_longest_sentence=g.max_words.mean(),
                source_mean_longest=g.source_max_words.mean())
            out.append(values)
        return pd.DataFrame(out).round(5)
    s=table(['method'])
    save(s,'overall');save(table(['method','language']),'by_language')
    save(table(['method','skill']),'by_family');save(table(['method','skill','language']),'by_family_language')
    save(df,'predictions');save(df[df.alert],'flagged_predictions');save(q,'candidate_audit')
    review=df[df.method=='cell6'][['id','language','skill','variant','complex_text','simple_text','fallback','alert']].copy()
    review=review.merge(df.pivot(index='id',columns='method',values='prediction').reset_index(),on='id',validate='one_to_one')
    review['changed_vs_guarded']=review.cell6.ne(review.guarded)
    for k in ['meaning_preserved','simpler','scope_correct','old_new_dates_correct','status_correct','comments']:review[k]=''
    save(review.sort_values(['alert','changed_vs_guarded','fallback'],ascending=[False,False,True]),'manual_review_120')
    save(review[review.fallback],'retained_originals')
    save(q.groupby(['id','language','skill']).agg(candidates=('prediction','size'),approved=('approved','sum')).reset_index(),'coverage')
    meta.update(test_sha256=TEST_HASH,development_overlap_check=AUDIT,unique_candidates=len(q),
                evaluation_only=True,methods=list(df.method.unique()),frozen_cell6_sha256=SIX_HASH)
    (folder/'run.json').write_text(json.dumps(meta,indent=2,default=str))
    (folder/'README.txt').write_text("""V5.1 Epoch 1 on the frozen 120-row V5.2 test partition. Three synthetic template families, 40 inputs per language.
guarded = Cell 5. cell6 = frozen Cell 6. All selectors share the same generated pool and cached E5 cosines.
The source and output are compared after normalization. Near-only excludes copies and requires >=90% overlap.
A fallback is a retained source, never a successful rewrite. Semantic similarity and flags cannot prove factual accuracy.
Inspect manual_review_120.csv for not-all vs all, postponed-from vs postponed-to, and received vs verified vs decided.
Collapsed pairs are identical normalized answers for both opposing prompts. Check for inversions separately.
The overlap check was run before packaging against source/target texts after Unicode normalization, punctuation removal and masking numbers.
Timing is batched GPU throughput. No fine-tuning or test-driven threshold selection. Retire this test set from independent use if you tune on its outputs.
""",encoding='utf8')
    path=folder.parent/(NAME+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.iterdir()):z.write(f,f.name)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(pd.read_csv(z.open('predictions.csv')))==720
        assert len(pd.read_csv(z.open('manual_review_120.csv')))==120
    print(s[['method','n','copied','near_only','rewritten','fallbacks','alerts','collapsed_pairs']].to_string(index=False))
    return path
def run(env):
    from google.colab import files
    import torch, transformers
    from transformers import AlbertTokenizer,MBartForConditionalGeneration,AutoModel,AutoTokenizer
    from tqdm.auto import tqdm
    if not torch.cuda.is_available():raise RuntimeError('A GPU is required. Choose a Colab GPU runtime.')

    frame=get_test()
    parent,weights=resolve(env)
    torch.manual_seed(42)
    baseline={}
    folder=Path(tempfile.mkdtemp(prefix='ab7_',dir='/content'))/NAME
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
        et=AutoTokenizer.from_pretrained(EMBEDDER,revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",trust_remote_code=False)
        em=AutoModel.from_pretrained(EMBEDDER,revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",trust_remote_code=False,use_safetensors=True).eval().cuda()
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
        raise RuntimeError('Cell 7 requires the same multilingual E5 scorer. Check Colab internet and rerun. No lexical fallback.') from exc
    elapsed=time.perf_counter()-start
    start=time.perf_counter()
    df,pool=rerank(frame,preds,cos)
    meta=dict(checkpoint='V5.1 Epoch 1',weight_sha256=weights,gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,transformers=transformers.__version__,generation_modes=METHODS,
        batch_size=6,max_new_tokens=256,do_sample=False,embedding_model=EMBEDDER,embedding_revision=revision,
        semantic_seconds_including_loading=elapsed,ranking_and_audit_seconds=time.perf_counter()-start,
        generation_seconds=float(times.seconds.sum()))
    path=report(folder,df,pool,meta)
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
    cell7_zip=run(globals())
